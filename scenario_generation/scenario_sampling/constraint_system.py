import itertools
import logging
import os
import sys
import traceback
import warnings
from collections import defaultdict

from graph_tool.search import DijkstraVisitor

from functools import lru_cache
from typing import Dict, Set, Tuple, Callable, Union, List, FrozenSet, Optional

import matplotlib.pyplot as plt
from tiv_reach import Polyhedron2VRep
from pypoman import compute_polytope_halfspaces, compute_polytope_vertices

import numpy as np
import scipy
import scipy.spatial
import scipy.sparse

from commonroad.common.util import Interval
from scenario_generation.scenario_sampling.base_config import ScenarioSamplingParamsBase
from scenario_generation.scenario_sampling.ego_monitor import EgoMonitor
from scenario_generation.scenario_sampling.reach_set import ReachIntCC, draw_polyh
from scenario_generation.scenario_sampling.util import ConstraintTypeExt, FeasibilityError, ApplyConstraintsMode
from scenario_generation.abstract_scenarios.actors import Actor
from scenario_generation.abstract_scenarios.predicates import RelationContinuous, ConstraintFuncType, LaneRelation, ORIGIN
from scenario_generation.abstract_scenarios.scenario import AbstractScenario

import networkx as nx
import graph_tool as gt
import graph_tool.all


class ConstraintSystem:
    """Creates constraint networks from scenario relations."""
    _constraint_graphs: Dict[int, Dict[ConstraintTypeExt, nx.MultiDiGraph]] = defaultdict(
        lambda: defaultdict(nx.MultiDiGraph))
    con_prob = {}

    def __init__(self, scenario_template: AbstractScenario, scene_sequence: Tuple[int, ...], new=True):
        self.conf: ScenarioSamplingParamsBase = scenario_template.conf
        self.actors: Dict[int, Actor] = scenario_template.actors
        # [scene_id][constraint_type]
        self.constraint_graphs = defaultdict(lambda: defaultdict(nx.MultiDiGraph))

        # init from scenes
        self.scenario_template: AbstractScenario = scenario_template
        self.ego_monitor = EgoMonitor(scenario_template)
        self.scene_sequence: Tuple[int,...] = scene_sequence
        self.new = new
        if not new:
            self.init_scenes()
        else:
            self.init_scenes_new()

        # caches linear constraints between actor pairs (reset using self.reset_constraints_cache in case constraints
        # are updated):
        self._constraints_cache_linear: Dict[int, Dict[ConstraintTypeExt], Dict[Tuple[int, int], Interval]] \
            = defaultdict(lambda: defaultdict(dict))

        # collects node pairs, which are not connected by a path
        self._no_path: Dict[int, Dict[ConstraintTypeExt, Set[Tuple[int, int]]]] = defaultdict(lambda: defaultdict(set))

    def draw_scene_constraint_schedule(self, ctype: ConstraintTypeExt, sort_by_actors=False) -> None:
        """
        Show the tightest constraint intervals between all combinations of actor pairs.
        :param ctype: constraint type
        :param sort_by_actors: if True, order plots by actor pair, otherwise: order by scenes.
        :return: None
        """
        ordered_actors = sorted(list(self.actors.keys()))
        actor_combinations = list(itertools.combinations(ordered_actors, r=2))
        dists = dict()

        for scene_id in self.scene_sequence:
            G_lin, prop = self.get_graph_view_gt(scene_id, ctype,
                                                 func_types=(ConstraintFuncType.CONST, ConstraintFuncType.LINEAR))
            for actor_a, actor_b in actor_combinations:
                dist_map = ConstraintSystem.dist_map(G_lin, ctype, scene_id, prop.value_type())
                dist_map_lb = ConstraintSystem.dist_map_lb(G_lin, ctype, scene_id, prop.value_type())
                pred_map = ConstraintSystem.pred_map(G_lin, ctype, scene_id)

                ub_map = gt.search.bellman_ford_search(G_lin, source=G_lin.vertex(actor_a), weight=prop, dist_map=dist_map,
                                                       pred_map=pred_map)[1]
                try:
                    ub = ub_map[G_lin.vertex(actor_b)]
                except (nx.NetworkXNoPath, nx.exception.NetworkXUnbounded):
                    ub = np.inf

                try:
                    lb = -gt.search.bellman_ford_search(G_lin, zero=0, source=G_lin.vertex(actor_b), weight=prop,
                                                        dist_map=dist_map_lb, pred_map=pred_map)[1][G_lin.vertex(actor_a)]
                except (nx.NetworkXNoPath, nx.exception.NetworkXUnbounded):
                    lb = -np.inf

                dists[(scene_id, (actor_a, actor_b))] = [lb, ub]

        all_dists = np.array(list(dists.values()))
        min_dist = np.min(all_dists[np.abs(all_dists[:,0]) != np.inf, 0])
        max_dist = np.max(all_dists[np.abs(all_dists[:,1]) != np.inf, 1])

        f, axs = plt.subplots(len(dists), 1, sharex=True)
        f.suptitle(f"Scene sequence {'->'.join([str(sc) for sc in self.scene_sequence])}")
        scene_id_buffer = None
        pair_buffer = None
        dist_keys = list(dists.keys())
        color = "r"
        if sort_by_actors is True:
            dist_keys = sorted(dist_keys, key=lambda x: x[1])

        for key, ax in zip(dist_keys, axs):
            scene_id, pair = key
            dist = dists[key]
            ax.grid(visible=True, axis="x")
            ax.get_yaxis().set_ticks([])
            ax.axis("equal")
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['bottom'].set_visible(True)
            ax.spines['left'].set_visible(False)
            ax.set_ylim([-0.01,0.01])
            if sort_by_actors is True:
                ax.set_ylabel(f"scene {scene_id}", rotation=0)
                if pair != pair_buffer:
                    color = "r" if color == "blue" else "blue"
                    ax.set_title(f"actors {pair[0]}->{pair[1]}")
            else:
                ax.set_ylabel(f"actors {pair[0]}->{pair[1]}", rotation=0)
                if scene_id != scene_id_buffer:
                    color = "r" if color == "blue" else "blue"
                    ax.set_title(f"scene {scene_id}")

            scene_id_buffer = scene_id
            pair_buffer = pair

            dist[0] = max(dist[0], min_dist)
            dist[1] = min(dist[1], max_dist)
            ax.plot(dist, [0, 0],  lw=5, c=color)
            if dist[0] > dist[1]:
              pass
            elif dist[1] - dist[0] <= 1e-3:
                ax.scatter([dist[0]], [0], marker="x", c=color)

        # plt.tight_layout(h_pad=0.5)
        plt.show(block=True)



    def check_template_feasibility(self, constr_types: List[ConstraintTypeExt] = None) -> Dict[int, bool]:
        """ :returns for every scene_id whether it it generally feasible or not"""
        if constr_types is None:
            constr_types = [ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION,
                            ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY]
        scene_feasibility = {}
        dummy_intervals = {typ: {a: [-np.inf, np.inf] for a in self.actors} for typ in constr_types}
        for s_id in self.scene_sequence:
            scene_feasibility[s_id] = \
                self.get_minimal_actor_bounds(scene_id=s_id, reach_intervals=dummy_intervals) is not None
        return scene_feasibility

    @property
    def constraint_graphs(self):
        return ConstraintSystem._constraint_graphs

    @constraint_graphs.setter
    def constraint_graphs(self, constraint_graphs):
        ConstraintSystem._constraint_graphs = constraint_graphs

    @property
    def scene_sequence(self) -> Tuple[int, ...]:
        return self._scene_sequence

    @scene_sequence.setter
    def scene_sequence(self, scene_sequence: Tuple[int, ...]):
        assert self.scenario_template.valid_scene_sequence(scene_sequence)
        self._scene_sequence = scene_sequence

    def init_scenes(self):
        for scene_id in self.scene_sequence:
            for r in self.scenario_template.scenes[scene_id].relations:
                if isinstance(r, (RelationContinuous, LaneRelation)):
                    r.retrieve_lon_constraints(self, scene_id)

            self._mirror_constraint_edges(scene_id)

    def init_scenes_new(self):
        for scene_id in self.scene_sequence:
            for r in self.scenario_template.scenes[scene_id].relations:
                if isinstance(r, (RelationContinuous, LaneRelation)):
                    r.retrieve_lon_constraints_new(self, scene_id)

    def _mirror_constraint_edges(self, scene_id):
        """Adds edges in opposite direction with negated lb/ub weights"""
        for g in self.constraint_graphs[scene_id].values():
            for u, v, k, data in g.edges(data=True, keys=True):
                if "mirror" in data and data["mirror"]:
                    data_tmp = {"lb": - data["ub"],
                                "ub": - data["lb"],
                                "func_type": data["func_type"],
                                "object": data["object"]}
                    g.add_edge(u_for_edge=v, v_for_edge=u, **data_tmp)

    def add_lat_constraint(self):
        pass

    def add_linear_position_constraint(self, var_list, coeffs, lb, ub):
        pass

    def get_reference_distance_lon(self, actor_0: int, actor_1: int, scene_id: int):
        return self.scenario_template.get_reference_distance_lon(self.scene_sequence, scene_id, actor_0, actor_1)

    @lru_cache(100)
    def get_graph_view(self, scene_id, ctype, func_types: Tuple[ConstraintFuncType, ...]) -> nx.MultiDiGraph:
        G: nx.MultiDiGraph = self.constraint_graphs[scene_id][ctype]

        def filter_edge(n1, n2, key):
            return G[n1][n2][key].get("func_type") in func_types

        return nx.MultiDiGraph(nx.subgraph_view(G, filter_edge=filter_edge))

    @classmethod
    @lru_cache(100)
    def get_graph_view_gt(cls, scene_id, ctype, func_types: Tuple[ConstraintFuncType, ...]) -> Tuple[
        graph_tool.Graph, any]:
        G: nx.MultiDiGraph = cls._constraint_graphs[scene_id][ctype]

        def filter_edge(n1, n2, key):
            return G[n1][n2][key].get("func_type") in func_types

        G = nx.MultiDiGraph(nx.subgraph_view(G, filter_edge=filter_edge))
        G_lin = gt.Graph()
        G_lin.set_fast_edge_removal(fast=True)
        weight_prop = G_lin.new_edge_property("float")
        G_lin.edge_properties["dist"] = weight_prop
        # print("sceneid", scene_id, ctype)
        for edge in G.edges.data("ub"):
            s = edge[0] if edge[0] is not ORIGIN else 0
            t = edge[1] if edge[1] is not ORIGIN else 0
            # try:
            #     e = G_lin.edge(s,t)
            # except ValueError:
            #     e = None
            # print(s, t, edge[2])
            if True:  # e is None:
                e = G_lin.add_edge(s, t)
                G_lin.ep["dist"][e] = edge[2]
            elif G_lin.ep["dist"][e] > edge[2]:
                G_lin.ep["dist"][e] = edge[2]

        # graph_tool.search.bellman_ford_search(G_lin,

        return G_lin, weight_prop

    def reset_constraints_cache(self, scene_id: int):
        self._constraints_cache_linear[scene_id] = defaultdict(dict)

    @lru_cache(100)
    def get_deduced_constraints(self, scene_id, ctypes: FrozenSet[ConstraintTypeExt]) \
            -> Dict[tuple, Dict[ConstraintTypeExt, Interval]]:
        """
        Deduce implicitly defined constraints via constraint graph.
        :param reach_sets: reachable sets for each actor_id.
        :param scene_id: scene id for constraint graph
        :param ctypes: type of constraints
        :return:
        """
        for ctype in ctypes:
            G_lin = self.get_graph_view(scene_id, ctype,
                                        func_types=(ConstraintFuncType.CONST, ConstraintFuncType.LINEAR))
            if len(G_lin.edges) > 0:
                constraints = {}
                for a in G_lin.nodes:
                    for b in G_lin.nodes:
                        if a == b or (a, b) in self._no_path[scene_id][ctype] or (b, a) in constraints:
                            continue

                        try:
                            constraints[(a, b)] = self._constraints_cache_linear[scene_id][ctype][(a, b)]
                            if self.new:
                                constraints[(b, a)] = self._constraints_cache_linear[scene_id][ctype][(b, a)]
                            # constraint has already been computed
                            continue
                        except KeyError:
                            pass

                        if self.new is False:
                            # TODO remove deprecated
                            try:
                                # min_dist_ = nx.shortest_path_length(G_lin, a, b, weight='lb')
                                min_dist = get_longest_path(a, b, G_lin, attr='lb')
                                max_dist = nx.shortest_path_length(G_lin, a, b, weight='ub', method="bellman-ford")
                            except nx.NetworkXNoPath:
                                self._no_path[scene_id][ctype].add((a, b))
                                continue

                            constraints[(a, b)] = Interval(min_dist, max_dist)
                        else:
                            try:
                                # min_dist_ = nx.shortest_path_length(G_lin, a, b, weight='lb')
                                min_dist = nx.shortest_path_length(G_lin, b, a, weight='ub', method="bellman-ford")
                                constraints[(b, a)] = min_dist
                            except nx.NetworkXNoPath:
                                self._no_path[scene_id][ctype].add((a, b))

                            try:
                                max_dist = nx.shortest_path_length(G_lin, a, b, weight='ub', method="bellman-ford")
                                constraints[(a, b)] = max_dist
                            except nx.NetworkXNoPath:
                                self._no_path[scene_id][ctype].add((b, a))

                stop = ORIGIN in [pair[0] for pair in constraints.keys()]
                self._constraints_cache_linear[scene_id][ctype] = constraints

        constraints_by_pairs = defaultdict(dict)
        for ctype in ctypes:
            for pair, c in self._constraints_cache_linear[scene_id][ctype].items():
                constraints_by_pairs[pair][ctype] = c
        return dict(constraints_by_pairs)

    @staticmethod
    def add_constant_bound(G: graph_tool.Graph, actor: int, lb: float, ub: float):
        def add_edge_nonredundant(s, t, v):
            # try:
            #     e = G.edge(s,t)
            # except ValueError:
            #     e = None
            if True:  # e is None:
                e = G.add_edge(s, t)
                G.ep["dist"][e] = v
            else:
                G.ep["dist"][e] = v
            return e

        edges = []
        e = add_edge_nonredundant(0, actor, ub)
        edges.append(e)
        e = add_edge_nonredundant(actor, 0, -lb)
        edges.append(e)
        return edges
        #
        # G.add_edge(ORIGIN, actor,
        #            ub=ub,
        #            func_type=ConstraintFuncType.CONST,
        #            mirror=False)
        # G.add_edge(actor, ORIGIN,
        #            ub=-lb,
        #            func_type=ConstraintFuncType.CONST,
        #            mirror=False)

    @classmethod
    @lru_cache(100)
    def dist_map(cls, g, ctype, scene_id, value_type):
        return g.new_vertex_property(value_type)

    @classmethod
    @lru_cache(100)
    def dist_map_lb(cls, g, ctype, scene_id, value_type):
        return g.new_vertex_property(value_type)

    @classmethod
    @lru_cache(100)
    def pred_map(cls, g, ctype, scene_id):
        return g.new_vertex_property("int64_t")

    def get_minimal_actor_bounds(self, scene_id: int, reach_intervals: Dict[ConstraintTypeExt, Dict[int, List]]) \
            -> Dict[ConstraintTypeExt, Dict[int, Interval]]:
        """
        Deduce implicitly defined constraints via constraint graph.
        :param reach_sets: reachable sets for each actor_id.
        :param scene_id: scene id for constraint graph
        :param ctypes: type of constraints
        :return:
        """
        bounds = {}
        edges_tmp = []
        breaking = False
        # class Visitor(DijkstraVisitor):
        #     def __init__(self, goal):
        #         self.goal = goal
        #
        #     def finish_vertex(self, u):
        #         ret = DijkstraVisitor.finish_vertex(self, u)
        #         if u==self.goal:
        #             raise NotImplementedError
        #         return ret

        for ctype, intervals in reach_intervals.items():
            edges_tmp = []

            bounds_tmp = {}

            G_lin, prop = self.get_graph_view_gt(scene_id, ctype,
                                                 func_types=(ConstraintFuncType.CONST, ConstraintFuncType.LINEAR))

            for a, interval in intervals.items():
                edges_tmp.extend(self.add_constant_bound(G_lin, a, interval[0], interval[1]))

            # fig = plt.figure()
            # gt.all.graph_draw(G_lin, vertex_size=0.02, mplfig=fig)
            # plt.show(block=True)
            # print(f"{ctype} has {G_lin.num_edges()} EDGES")
            dist_map = ConstraintSystem.dist_map(G_lin, ctype, scene_id, prop.value_type())
            dist_map_lb = ConstraintSystem.dist_map_lb(G_lin, ctype, scene_id, prop.value_type())
            pred_map = ConstraintSystem.pred_map(G_lin, ctype, scene_id)

            ub_map = gt.search.bellman_ford_search(G_lin, source=G_lin.vertex(0), weight=prop, dist_map=dist_map,
                                                   pred_map=pred_map)[1]
            for a in intervals:
                try:
                    # min_dist_ = nx.shortest_path_length(G_lin, a, b, weight='lb')
                    ub = ub_map[G_lin.vertex(a)]
                    # ub = nx.shortest_path_length(G_lin, ORIGIN, a, weight='ub', method="bellman-ford")
                except (nx.NetworkXNoPath, nx.exception.NetworkXUnbounded):
                    ub = np.inf
                # except:
                #     f=0

                try:
                    # map = gt.search.bellman_ford_search(G_lin, zero=0, source=G_lin.vertex(a), weight=prop, dist_map=dist_map_lb,
                    #                               pred_map=pred_map)[1]
                    # print(map)
                    lb = -gt.search.bellman_ford_search(G_lin, zero=0, source=G_lin.vertex(a), weight=prop,
                                                        dist_map=dist_map_lb, pred_map=pred_map)[1][G_lin.vertex(0)]
                except (nx.NetworkXNoPath, nx.exception.NetworkXUnbounded):
                    lb = -np.inf

                # print(lb, ub)
                try:
                    bounds_tmp[a] = Interval(lb, ub)
                except AssertionError:
                    # if lb - ub < 1e-2:
                    #     mid = (lb+ub) * 0.5
                    #     bounds_tmp[a] = Interval(mid - 1e-3, mid + 1e-3)
                    #     logging.getLogger(__name__).warning(
                    #         f"repair!!!!!!!!")
                    # else:
                    # logging.getLogger(__name__).warning(f"bounds of actor {a} fail with {lb:.2f} !< {ub:.2f}, scene {scene_id}, type {ctype}")
                    breaking = True
                    break

            for e in edges_tmp:
                G_lin.remove_edge(e)

            if breaking:
                # infeasible
                return None
            bounds[ctype] = bounds_tmp

        return bounds

    @lru_cache(120)
    def get_constraint_inequalities(self, scene_id, ctype) -> Tuple[np.ndarray, np.ndarray, Tuple[int]]:
        G_lin = self.get_graph_view(scene_id, ctype, func_types=(ConstraintFuncType.CONST, ConstraintFuncType.LINEAR))
        constraints = G_lin.edges(data="ub", keys=True)
        As = []
        bs = []
        actor_list = tuple(self.actors.keys())

        def ind2ind(ind):
            return actor_list.index(ind)

        def add_constr(constraints, scene_id):
            for a, b, kk, value in constraints:
                A = np.zeros([1, len(actor_list)], dtype='float32')
                if a != ORIGIN:
                    A[0, ind2ind(a)] = -1.
                if b != ORIGIN:
                    A[0, ind2ind(b)] = 1.

                bs.append(np.array([value], dtype='float32'))
                As.append(A)

        add_constr(constraints, scene_id)

        A = np.vstack(As)
        b = np.hstack(bs)
        return A, b, actor_list

    @lru_cache(10)
    def get_nonlinear_constraints(self, scene_id, ctype) -> Dict[tuple, Callable]:
        res = {}
        G_nonlin = self.get_graph_view(scene_id, ctype, func_types=(ConstraintFuncType.NONLINEAR,))
        if len(G_nonlin.edges) > 0:
            for a, b, f in G_nonlin.edges(data="func"):
                res[(a, b)] = f
        return res

    # def propagate_constraints(self, ctype:ConstraintTypeExt, scene_id=None, init_nodes=None):
    #     if scene_id is None:
    #         scene_ids = list(self.constraint_graphs.keys())
    #     else:
    #         scene_ids = [scene_id]
    #
    #     for scene_id in scene_ids:
    #         init_bounds = self.get_all_constant_bounds(scene_id=scene_id, ctype=ctype)
    #         for c in con_constr:

    def get_constant_constraint(self, scene_id: int, ctype: ConstraintTypeExt):
        const_constraints = []
        for (u, v, data) in self.constraint_graphs[scene_id][ctype].edges(data=True):
            if data['func_type'] == ConstraintFuncType.CONST:
                const_constraints.append((u, v))

        return const_constraints

    @lru_cache()
    def get_constant_bounds(self, scene_id: int, actor_id: int, ctype: ConstraintTypeExt) -> Interval:
        interval = Interval(-np.inf, np.inf)
        if self.constraint_graphs[scene_id][ctype].has_node(actor_id):
            in_edges = self.constraint_graphs[scene_id][ctype].in_edges(actor_id, data=True)
            for (u, v, data) in in_edges:
                if data['func_type'] == ConstraintFuncType.CONST:
                    try:
                        ub = self.get_deduced_constraints(scene_id, ctypes=frozenset({ctype}))[(u, v)][ctype]
                    except KeyError:
                        ub = np.inf
                    try:
                        lb = - self.get_deduced_constraints(scene_id, ctypes=frozenset({ctype}))[(v, u)][ctype]
                    except KeyError:
                        lb = -np.inf
                    interval = interval.intersection(Interval(lb, ub))

        return interval

    @lru_cache()
    def get_all_constant_bounds(self, scene_id: int, ctype: ConstraintTypeExt) -> Dict[int, Interval]:
        initial_bounds = {}
        for a in self.actors:
            initial_bounds[a] = self.get_constant_bounds(scene_id, a, ctype)

        return initial_bounds

    @lru_cache()
    def get_leader(self, actor_id: int, scene_id: int):
        self.scene_sequence

    def apply_nonlinear_constraints(self, reachsets: Dict[int, ReachIntCC],
                                    scene_id, ctype: ConstraintTypeExt, dbg_plot=False,
                                    force_plot=False) -> bool:

        constraints = self.get_nonlinear_constraints(scene_id, ctype)
        for (a, b), func in constraints.items():
            func(reachsets[a], reachsets[b])
            if reachsets[a].is_empty or reachsets[b].is_empty:
                return False

        return True

    def apply_non_reversing_constraints(self, reachsets: Dict[int, ReachIntCC], reachsets_next: Dict[int, ReachIntCC]):
        """
        Ensures that vehicles don't drive backwards.
        :param reachsets:
        :return: True if result is non-empty for all actors
        """
        for a, reachset_t in reachsets.items():
            if not reachsets_next[a].clip_less_equal(reachset_t):
                return False
        return True

    def apply_linear_constraints_shortest_path(self, reachsets: Dict[int, ReachIntCC],
                                               scene_id, ctypes: FrozenSet[ConstraintTypeExt], dbg_plot=False,
                                               force_plot=False) -> bool:
        reach_intervals = {ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION:
                               {a: r.min_max_x for a, r in reachsets.items()},
                           ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY:
                               {a: r.min_max_y for a, r in reachsets.items()}
                           }
        fixed_actors = defaultdict(list)
        for ct, intervals in reach_intervals.items():
            for a, inter in intervals.items():
                if inter[1]-inter[0] < 5e-2:
                    fixed_actors[ct].append(a)
        # print("new time")
        # t0 = time.time()
        constraints = self.get_minimal_actor_bounds(scene_id, reach_intervals)
        if constraints is None:
            return False
        # print(time.time()-t0)
        # t0 = time.time()
        # print(time.time() - t0)

        # for ctype, contr_tmp in constraints.items():
        #     for a, dd in contr_tmp.items():
        #         if a in fixed_actors[ctype]:
        #             continue
        #
        #         # print(a, dd)
        #         try:
        #             assert np.isclose(dd.start,constraints2[ctype][a].start, atol=1e-3)
        #             assert np.isclose(dd.end, constraints2[ctype][a].end, atol=1e-3)
        #         except:
        #             print(a, dd, " vs.\n", constraints2[ctype][a])
        feasible = True
        for a, reach in reachsets.items():
            # print("new")
            if a not in fixed_actors[ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION]:
                v = reach.poly_reach.set_min_x(constraints[ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION][a].start)
                if not v:
                    return False
                v = reach.poly_reach.set_max_x(constraints[ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION][a].end)
                if not v:
                    return False
            if a not in fixed_actors[ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY]:
                v = reach.poly_reach.set_min_y(constraints[ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY][a].start)
                if not v:
                    return False
                v = reach.poly_reach.set_max_y(constraints[ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY][a].end)
                if not v:
                    return False
        return True

    def apply_linear_constraints(self, reachsets: Dict[int, ReachIntCC],
                                 scene_id, ctypes: FrozenSet[ConstraintTypeExt], dbg_plot=False,
                                 force_plot=False) -> bool:

        constraints = self.get_deduced_constraints(scene_id, ctypes)
        feasible = True
        for (a, b), pair_constraints in constraints.items():
            if a == ORIGIN:
                reach_a = ORIGIN
            else:
                reach_a = reachsets[a]
            if b == ORIGIN:
                reach_b = ORIGIN
            else:
                reach_b = reachsets[b]

            # assert not(reach_b.is_empty or reach_a.is_empty), f"{a},{b}"
            # print(a, b, interval, 'scene', scene_id, ctype)
            # if dbg_plot:
            reacha__ = ReachIntCC.copy(reach_a)
            reachb__ = ReachIntCC.copy(reach_b)
            # print(a,b, interval, 'scene', scene_id, ctype)
            d_pos = pair_constraints.get(ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION, None)
            d_vel = pair_constraints.get(ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY, None)
            # print("scene", scene_id,"pair",a, b, "P", d_pos)
            # print("scene", scene_id,"pair", a, b, "V",d_vel)
            # feasible = reach_a.poly_reach.filter_inconsistent_states(
            #     reach_b.poly_reach,
            #     1 if d_pos is not None else 0,
            #     1 if d_vel is not None and (ORIGIN in (a,b) or (a,b) in ((2,3),(3,2))) else 0,
            #     d_pos,
            #     d_vel)

            if d_pos is not None:
                feasible = reach_a.clip_less_equal(reach_b, d_pos, axis=0)
            if d_vel is not None:
                feasible = feasible and reach_a.clip_less_equal(reach_b, d_vel, axis=1)
            if ORIGIN not in (a, b) and (reach_b.is_empty or reach_a.is_empty):
                plt.close("all")
                plt.figure()
                draw_polyh(reacha__, c="g", ls="--", lw=3)
                draw_polyh(reachb__, c="r", ls="--", lw=3)
                draw_polyh(reach_a, c="g")
                draw_polyh(reach_b, c="r")
                plt.show(block=True)
            # assert not (reach_b.is_empty or reach_a.is_empty), f"{a},{b}"
            if force_plot or (not feasible and dbg_plot):
                warnings.warn(f"EMPTY! {a} - {b} interval: {d_pos}, {d_vel} scene {scene_id} ctype")
                break

        return feasible

    def apply_linear_constraints_system(self, reachsets: Dict[int, ReachIntCC],
                                        scene_id, ctypes: FrozenSet[ConstraintTypeExt], dbg_plot=False,
                                        force_plot=False) -> bool:
        # TODO: might be faster using sagemath (with PPL backend)
        if set(ctypes) != frozenset({ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION,
                                     ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY}):
            # warnings.warn('Not implemented yet')
            return True  # TODO: correctly implement
        constraints_s = self.get_deduced_constraints(scene_id, ctypes)
        feasible = True

        actor_list = list(reachsets.keys())

        As = []
        bs = []
        i_0 = 0
        # plt.figure()
        # t0 = time.time()
        colors = ["k", "r", "g"]
        # plt.close('all')
        # plt.figure()
        for i_a, (a, reach) in enumerate(reachsets.items()):
            reach.poly_reach.simplify(0.2, 15, 10)
            reach.poly_reach.remove_duplicates_all(1e-5)
            vertices = reach.poly_reach.get_vertices()
            print(f"start {a}, {len(vertices)}")
            # plt.fill(vertices[:, 0], vertices[:, 1], fill=False, c=colors[i_a])
            try:
                A_, b_ = compute_polytope_halfspaces(vertices)
            except RuntimeError:
                traceback.print_exc()
                # plt.show(block=True)
                print("FAILASDFSDF")
                return True
            # indi = random.sample(range(len(A_)),k=min(len(A_), 15))
            # print(b_.shape)
            # A_ = A_[indi,:]
            # b_ = b_[indi]
            # plt.fill(vertices[:, 0], vertices[:, 1], fill=False, c=colors[i_a])
            As.append(A_)
            bs.append(b_)

        # plt.show(block=True)
        # As_copy = deepcopy(As)
        # bs_copy = deepcopy(bs)
        def ind2ind(ind, v):
            return actor_list.index(ind) * 2 + v

        Als = []

        def add_constr(constraints):
            for (a, b), c_tmp in constraints.items():
                for ctype, value in c_tmp.items():
                    if ctype == ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION:
                        ind = 0
                    elif ctype == ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY:
                        ind = 1
                    else:
                        continue
                    # if ORIGIN in (a,b):
                    #     continue
                    A = np.zeros([1, 2 * len(actor_list)], dtype='float32')
                    if a != ORIGIN:
                        A[0, ind2ind(a, ind)] = -1.
                    if b != ORIGIN:
                        A[0, ind2ind(b, ind)] = 1.

                    if value >= 1e-15:
                        bs.append(np.array([value], dtype='float32'))
                        Als.append(A)

        add_constr(constraints_s)

        A = scipy.linalg.block_diag(*As)
        A_l = np.vstack(Als)
        A = np.vstack((A, A_l))
        b = np.hstack(bs)
        # project
        ineq = (A, b)
        # plt.figure()
        # print("convertsion time:", time.time() - t0)
        # t0 = time.time()
        try:
            V = np.array(compute_polytope_vertices(A, b), dtype=float)
        except RuntimeError:
            # try:
            #     V = np.array(compute_polytope_vertices(scipy.linalg.block_diag(*As_copy), np.hstack(bs_copy)), dtype=float)
            #     print("No error")
            # except:
            #     warnings.warn("Still an error")
            #     traceback.print_exc()
            #
            # for a, r in reachsets.items():
            #     plt.figure()
            #     draw_polyh(r)
            #     plt.show()
            # plt.show(block=True)
            return True
        except Exception:
            traceback.print_exc()
            for a, r in reachsets.items():
                plt.figure()
                draw_polyh(r)
                plt.show()
            plt.show(block=True)

        for i0, a in enumerate(actor_list):
            i00 = 2 * i0
            i1 = i00 + 1
            if V.size == 0:
                return False
            V_new = np.unique(V[:, i00:i1 + 1], axis=0)
            if V_new.shape[0] < 3:
                continue
            try:
                qhull = scipy.spatial.ConvexHull(V_new)
            except scipy.spatial.qhull.QhullError:
                continue
            vertices = qhull.points[qhull.vertices]
            reachsets[a].poly_reach = Polyhedron2VRep(vertices)
            # plt.fill(vertices[:,0],vertices[:,1], c=colors[i0], fill=False)

        # print("timV", time.time() - t0)
        # p = PolyhedronS(ieqs=np.hstack([b.reshape([-1,1]), -A]), backend="cdd")
        # v = np.array([v.vector() for v in p.Vrepresentation()])
        # for i_a, a in enumerate(actor_list):
        #     qhull = scipy.spatial.ConvexHull(v[:,2*i_a:2*i_a+2])
        #     vertices = qhull.points[qhull.vertices]
        #     reachsets[a].poly_reach = Polyhedron2VRep(vertices)
        # def pr(x): return [x[2*i_a], x[2*i_a+1]]
        # pproj = Projection(p, pr)().render_points_2d()
        # v
        # print(pproj)
        # for i_a, a in enumerate(actor_list):
        #     n = A.shape[1]  # dimension of the original polytope
        #     p = 2
        #     E = np.zeros((p, n))
        #     E[0, 2*i_a] = 1.
        #     E[1, 2*i_a+1] = 1.
        #     f = np.zeros(p)
        #     C = np.zeros(n).reshape((1, n))
        #     d = np.array([0])
        #     ineq = (A, b)  # A * x <= b
        #     eq = (C, d)
        #     proj = (E, f)  # proj(x) = E * x + f
        #     t0 = time.time()
        #     vertices = np.array(project_polytope(proj, ineq, eq=eq, method='bretl'))# + np.array([[0,i_a*0.1]])
        #     reachsets[a].poly_reach = Polyhedron2VRep(vertices)
        # V = compute_polytope_vertices(A, b)
        # print("tim", time.time()-t0)
        # for i_a, a in enumerate(actor_list):
        #     vertices = reachsets[a].poly_reach.get_vertices()
        #     plt.fill(vertices[:,0], vertices[:,1], fill=False, c=colors[i_a])
        #
        # plt.show(block=True)
        return feasible

    def apply_constraints(self, reachsets: Dict[int, ReachIntCC],
                          scene_id, ctypes: FrozenSet[ConstraintTypeExt], dbg_plot=False,
                          force_plot=False, reachsets_next=None, reachsets_prev=None) -> bool:
        # return True
        # TODO: activate!
        assert not (reachsets_next is not None and reachsets_prev is not None)
        feasible = True
        if reachsets_next is not None:
            feasible = self.apply_non_reversing_constraints(reachsets, reachsets_next)
        elif reachsets_prev is not None:
            feasible = self.apply_non_reversing_constraints(reachsets_prev, reachsets)

        if feasible is False:
            return feasible

        # feasible = self.apply_linear_constraints(reachsets, scene_id, ctypes, dbg_plot, force_plot)
        if self.conf.apply_constraints_mode == ApplyConstraintsMode.shortest_path:
            self.apply_linear_constraints_shortest_path(reachsets, scene_id, ctypes, dbg_plot, force_plot)
        elif self.conf.apply_constraints_mode == ApplyConstraintsMode.polytope_intersection:
            feasible = self.apply_linear_constraints_system(reachsets, scene_id, ctypes, dbg_plot, force_plot)

        # feasible = self.apply_linear_constraints(reachsets, scene_id, ctypes, dbg_plot, force_plot)
        if feasible is False:
            return feasible
        for ctype in ctypes:
            feasible = self.apply_nonlinear_constraints(reachsets, scene_id, ctype, dbg_plot, force_plot)
            if feasible is False:
                return feasible
        return feasible

    def check_scene_feasibility(self, reachsets: Dict[int, ReachIntCC],
                                scene_id: int):
        """
        Returns time steps at which scene specifications are fulfilled.
        :param reachsets:
        :param constraint_system:
        :param scene_id:
        :return:
        """

        ctypes = tuple(self.constraint_graphs[scene_id].keys())
        reachsets_copy = {a: r.__copy__() for a, r in reachsets.items()}
        feasible = self.apply_constraints(reachsets_copy, scene_id, ctypes=ctypes)

        return feasible, reachsets_copy if feasible else None

    def apply_all_constraints(self, template_node, t=0):
        feasible = self.apply_constraints(template_node.reachsets[t], template_node.scene_id_trace[t],
                                          ctypes=frozenset({ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION,
                                                            ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY}))
        return feasible


def get_longest_path(source, target, g, attr):
    path = list(nx.all_simple_paths(g, source, target))
    lengths = []
    for path_tmp in path:
        l_tmp = 0.0
        for u, v in zip(path_tmp[0:-1], path_tmp[1:]):
            # data = g.get_edge_data(u, v)
            # max(data, key=lambda key: data[key][attr])
            data = dict(g.get_edge_data(u, v)).values()
            l_tmp += max(data, key=lambda x: x[attr])[attr]

        lengths.append(l_tmp)

    return max(lengths)


CON2AXIS = {ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION: 0,
            ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY: 1,
            ConstraintTypeExt.LATERAL_CURVILINEAR_POSITION: 0,
            ConstraintTypeExt.LATERAL_CURVILINEAR_VELOCITY: 1}

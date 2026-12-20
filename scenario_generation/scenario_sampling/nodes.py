import itertools
import logging
import os.path
import random
import traceback
import uuid
import warnings
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from copy import deepcopy, copy
from functools import lru_cache
from multiprocessing.pool import ThreadPool
from typing import Set, Union, List, Tuple, Dict, Iterable, Optional, Any, Type

import networkx as nx
import numpy as np
from commonroad.common.util import Interval
from commonroad.geometry.shape import Rectangle
from commonroad.prediction.prediction import TrajectoryPrediction
from commonroad.scenario.obstacle import DynamicObstacle

from commonroad.scenario.scenario import Scenario, ScenarioID
from commonroad.scenario.trajectory import Trajectory, State
from commonroad.visualization.mp_renderer import MPRenderer
from commonroad_dc.geometry.util import compute_orientation_from_polyline
import matplotlib as mpl
from matplotlib import pyplot as plt
from motion_planners.motion_planner import PlannerResult, Planner, EgoPlannerNotFoundError

from scenario_generation.scenario_sampling.constraint_system import ConstraintSystem
from scenario_generation.scenario_sampling.mcts.logger import NodeStatType
from scenario_generation.scenario_sampling.mcts.mcts import MCTSNode, MCTS
from scenario_generation.common.trajectory import TrajSlotType, TrajData, StateType as ST, StateType
from scenario_generation.scenario_sampling.reach_set import ReachIntCC, draw_polyh
from scenario_generation.common.opt_utils import Constraints
from scenario_generation.scenario_sampling.util import SamplingDirection, ConstraintTypeExt, FeasibilityError, \
    CycleActorGenerator, CycleActorGeneratorBackward, TemplateComplianceError, FailureCriterionError
from scenario_generation.abstract_scenarios.scenario import AbstractScenario

logger = logging.getLogger("scenario_generation.scenario_sampling")


class HierarchicalScenarioNode(MCTSNode, ABC):
    # MCTSNode functions
    @property
    def is_terminal(self):
        """Only lowest-hierarchy node can be terminal"""
        return False

    def reward(self):
        """Only lowest-hierarchy node has non-zero implemented"""
        return 0

    # other functions
    hierarchy: float = None
    _node_counter: int = 0
    equal_hierarchy = False

    def __init__(self,
                 node_u: Union[None, "HierarchicalScenarioNode"],
                 nodes_l: Union[List["HierarchicalScenarioNode"], None], node_id: int):

        if node_id is None:
            node_id = HierarchicalScenarioNode._node_counter
            HierarchicalScenarioNode._node_counter += 1
        else:
            assert node_id > HierarchicalScenarioNode._node_counter
            HierarchicalScenarioNode._node_counter = max(node_id + 1, HierarchicalScenarioNode._node_counter + 1)

        self._node_id = node_id + 0
        self._node_u = None
        self.node_u = node_u
        self._nodes_l: Set[HierarchicalScenarioNode] = nodes_l if nodes_l is not None else set()
        self.nodes_l = nodes_l
        self.is_falsifying = False

    @property
    def nodes_l(self) -> Set["HierarchicalScenarioNode"]:
        return self._nodes_l

    @nodes_l.setter
    def nodes_l(self, nodes_l):
        if nodes_l is not None:
            for n in nodes_l:
                self.add_node_l(n)

    @property
    def node_u(self) -> "HierarchicalScenarioNode":
        return self._node_u

    @node_u.setter
    def node_u(self, node_u):
        self.add_node_u(node_u)

    @property
    def node_id(self):
        try:
            return self._node_id
        except AttributeError:
            # possibly required when unpickling a single node
            self._node_id = hash(uuid.uuid1())
            return self._node_id

    @node_id.setter
    def node_id(self, _):
        raise ValueError()

    def add_node_l(self, node_l: "HierarchicalScenarioNode"):
        if node_l.equal_hierarchy is False:
            assert node_l.hierarchy == self.hierarchy + 1
        else:
            assert node_l.hierarchy == self.hierarchy

        if node_l not in self.nodes_l:
            self._nodes_l.add(node_l)
            node_l.add_node_u(self)

    def add_node_u(self, node_u: "HierarchicalScenarioNode"):
        if self.hierarchy > 0:
            if self.equal_hierarchy is False:
                assert node_u.hierarchy == self.hierarchy - 1
            else:
                assert node_u.hierarchy == self.hierarchy
        else:
            assert node_u is None
            return

        if self._node_u is None or self._node_u != node_u:
            self._node_u = node_u
            node_u.add_node_l(self)

    def create_networkx_tree(self, bool_fun=None):
        """
        Creates networkX network from all descendants
        :param bool_fun: add edge only if returns True
        :return: nx.Graph
        """
        G = nx.Graph()
        self._add_egdes_to_nx_grap(G, bool_fun)
        return G

    def _add_egdes_to_nx_grap(self, G: nx.Graph, bool_fun=None):
        """
        Recursively add edges to children.
        :param G:
        :return:
        """
        if self.node_u is not None:
            if bool_fun is None or bool_fun(self) is True:
                G.add_edge(self.node_u.node_id, self.node_id)
            else:
                return
        for n in self.nodes_l:
            n._add_egdes_to_nx_grap(G, bool_fun)

    def __hash__(self):
        return self.node_id

    def __eq__(self, other: "HierarchicalScenarioNode"):
        return self.node_id == other.node_id

    def delete_node_l(self, node: "HierarchicalScenarioNode"):
        if node in self.nodes_l:
            self.nodes_l.remove(node)
        else:
            KeyError(f"node {node.__class__} with id {node.node_id} not among nodes_l!")

    def __del__(self):
        if hasattr(self, "node_u") and self.node_u is not None and hasattr(self.node_u, "_nodes_l"):
            try:
                self.node_u.nodes_l.remove(self)
            except:
                pass
        if hasattr(self, "_nodes_l") and self.nodes_l is not None:
            for node_l in self.nodes_l:
                try:
                    del node_l
                except:
                    continue

    def __str__(self):
        return type(self).__name__ + " "

    def __repr__(self):
        return str(self)

    @abstractmethod
    def prop_string(self, decimals: int):
        "Short string describing important properties of the node"
        pass


class ScenarioRoot(HierarchicalScenarioNode):
    def simulate(self, mcts: "MCTS") -> Tuple[MCTSNode, List[MCTSNode]]:
        """
        Returns random scenario. Not intended for use in MCTS.
        :param mcts:
        :return:
        """
        child = mcts.get_random_child(self)
        terminal_node, extended_path = child.simulate(mcts)
        extended_path = [child] + extended_path
        return terminal_node, extended_path

    def create_child_from_value(self, value: Tuple[int, ...]):
        """
        :param value: sequence of scene IDs
        :return:
        """
        return SequenceNode.initialize(value, self)

    @lru_cache()
    def find_children(self):
        return self.scenario_template.get_all_scene_sequences()

    @property
    def value(self):
        return 0

    hierarchy = 0

    def __init__(self, scenario_template: AbstractScenario,
                 s_intervals: Dict[int, Interval],
                 v_intervals: Dict[int, Interval],
                 nodes_l: Union[List["HierarchicalScenarioNode"], None] = None, node_id: int = None):
        super().__init__(None, nodes_l, node_id)
        self.scenario_template: AbstractScenario = scenario_template
        self.s_intervals = s_intervals
        self.v_intervals = v_intervals
        self.ego_vehicle_predictor = self.scenario_template.conf.predictor.from_conf(
            conf=self.scenario_template.conf,
            **self.scenario_template.conf.predictor_kwargs)

    def prop_string(self, decimals: int):
        return "root"


class SequenceNode(HierarchicalScenarioNode):
    """Defines the sequence of scenes in the scenario."""

    """MCTSNode functions"""

    @property
    def value(self):
        return self.scene_sequence

    def simulate(self, mcts: MCTS, return_level: Type["MCTSNode"] = None) -> Tuple[MCTSNode, List[MCTSNode]]:
        child = mcts.get_random_child(self)
        terminal_node, extended_path = child.simulate(mcts, return_level)
        extended_path = [child] + extended_path
        return terminal_node, extended_path

    def find_children(self):
        return ["template"]

    def create_child_from_value(self, value):
        return TemplateNode.init_from_sequence_node(self)

    """HierarchicalScenarioNode node functions"""
    hierarchy = 1

    @property
    def node_u(self) -> ScenarioRoot:
        return self._node_u

    @property
    def root_node(self):
        return self.node_u

    @node_u.setter
    def node_u(self, node_u):
        self.add_node_u(node_u)

    def __init__(self,
                 node_u: ScenarioRoot,
                 nodes_l: Union[HierarchicalScenarioNode, None],
                 node_id: Union[int, None],
                 scene_sequence: Tuple[int, ...]):
        super().__init__(node_u=node_u, nodes_l=nodes_l, node_id=node_id)
        self.scene_sequence: Tuple[int, ...] = scene_sequence
        self.con_sys = ConstraintSystem(self.node_u.scenario_template, scene_sequence)
        self.ego_planner = \
            self.con_sys.conf.ego_vehicle_planner(
                self.con_sys.conf,
                predictor=self.root_node.ego_vehicle_predictor,
                reference_path=np.array(self.con_sys.scenario_template.get_reference_path(
                    self.con_sys.scenario_template.ego_actors[0], self.scene_sequence).cosy.reference_path()),
                scenario_template=self.con_sys.scenario_template)

    @classmethod
    def initialize(cls, scene_sequence: Tuple[int, ...], root_node: ScenarioRoot):
        scene_feasibility = ConstraintSystem(root_node.scenario_template, scene_sequence).check_template_feasibility()
        if False in scene_feasibility.values():
            raise ValueError \
                (f"Infeasible scene specifications in scene(s) "
                 f"{', '.join([str(sc_id) for sc_id, feasible in scene_feasibility.items() if feasible is False])}!")
        return cls(node_u=root_node, nodes_l=None, node_id=None,
                   scene_sequence=scene_sequence)

    def __str__(self):
        return super(self.__class__).__str__() + f"seq: {self.scene_sequence}, id: {self.node_id}"

    def prop_string(self, decimals: int):
        return f"seq:{'|'.join([str(s) for s in self.scene_sequence])}"


class TemplateNode(HierarchicalScenarioNode):
    """Defines the scene durations and stores pre-sampling reachsets. Upon creation using classmethods,
    reachsets of a template nodes are always propagated for the maximum duration of the current scene
    (either max scene duration, max time or no feasible transition of current scene) and
    possible transitions to next scene are checked."""

    """MCTSNode functions"""

    @property
    def value(self):
        return list(self.scene_durations.values())

    def simulate(self, mcts: MCTS, return_level=None) -> Tuple[MCTSNode, List[MCTSNode]]:
        # mcts.log.warning(f"leaf.simulate {self.__class__.__name__}")
        node = self
        extended_path = []
        while type(node) == TemplateNode:
            node = mcts.get_random_child(node)
            extended_path.append(node)

        # simulate longitudinal node until end or planner is not scenario-compliant anymore
        if node.return_level_reached(return_level):
            return node, extended_path
        else:
            terminal_node = node.simulate(mcts, return_level)
            return terminal_node, extended_path

    def find_children(self) -> Union[List[Tuple[int]], Interval]:
        """
        :returns: time possible intervals for duration to next scene from scene_sequence.
        """
        if self.next_scene() is None:
            return SamplingOrderNode.possible_sampling_orders(self.con_sys.scenario_template.actors.keys(),
                                                              set(self.con_sys.scenario_template.ego_actors))
        else:
            trans_interval = self.trans_interval(self.next_scene())
            return trans_interval

    def create_child_from_value(self, value):
        if type(value) == tuple:
            sampling_orders = self.find_children()
            sampling_order = sampling_orders[np.random.randint(0, len(sampling_orders))]
            # sampling_order = [1,3,2] # TODO: FIX!!
            # warnings.warn('fixed order!!')
            return SamplingOrderNode.init_from_template_node(sampling_order, self)
        elif type(value) == int:
            # feasible_interval = self.find_children()
            # t_branch = self.con_sys.conf.scene_duration_sampler(feasible_interval.start, feasible_interval.end)
            return TemplateNode._branch_new_scene(self, t_branch=value)
        else:
            raise ValueError(f"no child for type {type(value)}")

    """HierarchicalScenarioNode node functions"""
    hierarchy = 2

    @property
    def scene_sequence(self):
        return self.node_init.node_u.scene_sequence

    @property
    def scene_durations(self):
        return Counter(self.scene_id_trace.values())

    @property
    def time_max(self):
        return max(self.reachsets, key=int)

    @property
    def con_sys(self) -> ConstraintSystem:
        return self.node_init.node_u.con_sys

    @property
    def node_u(self) -> Union[SequenceNode, "TemplateNode"]:
        return self._node_u

    @node_u.setter
    def node_u(self, node_u):
        self.add_node_u(node_u)

    @lru_cache()
    def next_scene(self, steps=0) -> Optional[int]:
        if self.current_scene in self.scene_sequence[-1 - steps:]:
            return None
        else:
            return self.scene_sequence[self.scene_sequence.index(self.current_scene) + 1 + steps]

    @lru_cache(10)
    def scene_id_seq(self, t_max=-1) -> Tuple[int, ...]:
        seq = []
        if t_max == -1:
            t_max = self.time_max

        for t in range(t_max):
            sid = self.scene_id_trace[t]
            if sid not in seq:
                seq.append(sid)
        return tuple(seq)

    def reachsets_by_t_max(self, t_max: int):
        return {t: self.reachsets[t] for t in range(t_max)}

    def scene_id_trace_by_t_max(self, t_max: int):
        return {t: self.scene_id_trace[t] for t in range(t_max)}

    def scene_trans_feasible_by_t_max(self, t_max: int):
        return {t: self.scene_trans_feasible[t] for t in range(t_max)}

    def __init__(self,
                 node_u: Union[SequenceNode, "TemplateNode"],
                 nodes_l: Union["LongitudinalNode", None],
                 node_id: Optional[int],
                 reachsets: Dict[int, Dict[int, ReachIntCC]],
                 scene_id_trace: Dict[int, int],
                 scene_trans_feasible: Dict[int, Set[int]],
                 ):
        self.equal_hierarchy = True if type(node_u) == TemplateNode else False
        super().__init__(node_u, nodes_l, node_id)
        self.reachsets: Dict[int, Dict[int, ReachIntCC]] = reachsets
        self.scene_trans_feasible: Dict[int, Set[int]] = scene_trans_feasible
        self.scene_id_trace: Dict[int, int] = scene_id_trace
        # node of initial scene
        self.node_init: "TemplateNode" = self if type(node_u) == SequenceNode else node_u.node_init
        self.current_scene = self.scene_id_trace[max(self.scene_id_trace)]

    @classmethod
    def init_from_sequence_node(cls, sequence_node: SequenceNode) -> "TemplateNode":
        reachsets = defaultdict(dict)
        s_intervals = sequence_node.node_u.s_intervals
        v_intervals = sequence_node.node_u.v_intervals
        for a in sequence_node.con_sys.actors:
            reachsets[0][a] = ReachIntCC.initialize(s_intervals[a].start, s_intervals[a].end, v_intervals[a].start,
                                                    v_intervals[a].end, sequence_node.con_sys.conf)

        t_node = cls(node_u=sequence_node, nodes_l=None, node_id=None, reachsets=reachsets,
                     scene_id_trace={0: sequence_node.scene_sequence[0]}, scene_trans_feasible={})
        feasible = t_node.con_sys.apply_all_constraints(t_node)
        if not feasible:
            # fails if constraints + initial intervals result in empty set
            # (constraints are already checked in SequenceNode.initialize)
            raise ValueError(f"Initial intervals not feasible for scene constraints {t_node.scene_sequence[0]}!")
        t_node._propagate_reachsets()
        return t_node

    @classmethod
    def _branch_new_scene(cls, template_node: "TemplateNode",
                          t_branch: int = -1):
        if t_branch == -1:
            t_branch = template_node.time_max - 1

        scene_id = template_node.next_scene()
        next_scene_id = template_node.next_scene(steps=1)
        template_node_new = TemplateNode(node_u=template_node,
                                         nodes_l=None,
                                         node_id=None,
                                         reachsets=deepcopy(template_node.reachsets_by_t_max(t_branch)),
                                         scene_id_trace=deepcopy(template_node.scene_id_trace_by_t_max(t_branch)),
                                         scene_trans_feasible=deepcopy(
                                             template_node.scene_trans_feasible_by_t_max(t_branch)))
        template_node_new.scene_id_trace[t_branch] = scene_id
        template_node_new._propagate_reachsets(initial_t=t_branch - 1,
                                               scene_id_prop=scene_id,
                                               scene_ids_trans_check=[
                                                   next_scene_id] if next_scene_id is not None else None)
        return template_node_new

    def add_time_step(self, time_step: int, scene_id: int, reachsets: Dict[int, ReachIntCC]):
        assert time_step == 0 or scene_id in self.scene_trans_feasible[time_step - 1]
        self.scene_id_trace[time_step] = scene_id
        self.reachsets[time_step] = reachsets
        self.current_scene = scene_id

    def trans_interval(self, scene_id: int):
        """Get minimal and maximal time-step at which transition to scene_id is feasible."""
        t = [t for t, trans in self.scene_trans_feasible.items() if scene_id in trans]
        return self._correct_interval(Interval(min(t), max(t)), self.scene_sequence)

    def _propagate_reachsets(self,
                             scene_id_prop: int = None,
                             scene_ids_trans_check: Iterable[int] = None,
                             initial_t=None,
                             n_steps_max: int = None,
                             consider_scene_max_duration: bool = True):
        """
        :param scene_id_prop: scene ID whose constrained are used during propagation
        :param scene_ids_trans_check: scene IDs for which transitions are checked
        :param initial_t: time step of the initial set
        :param n_steps_max: max. number of propagated time steps
        :param consider_scene_max_duration: propagate not more steps than defined by scenario template
        :return:
        """
        if initial_t is None:
            initial_t = self.time_max
        if scene_id_prop is None:
            scene_id_prop = self.current_scene
        if scene_ids_trans_check is None and scene_id_prop != self.scene_sequence[-1]:
            scene_ids_trans_check = [self.scene_sequence[self.scene_sequence.index(scene_id_prop) + 1]]

        if n_steps_max is None:
            n_steps_max = self.con_sys.conf.t_f - initial_t
        else:
            n_steps_max = min(n_steps_max, self.con_sys.conf.t_f - initial_t)

        if consider_scene_max_duration is True:
            n_steps = min(n_steps_max,
                          self.con_sys.scenario_template.scenes[scene_id_prop] \
                          .duration_range_int(self.con_sys.conf.dt).end)
        else:
            n_steps = n_steps_max

        # print(node_id, self.node_id)
        for t in range(initial_t, initial_t + n_steps):
            next_t = t + 1
            if scene_id_prop is None:
                scene_id_prop = self.scene_id_trace[t]

            # if scene_id_prop != self.scene_id_trace[t]:
            #     break
            # # branch off new node
            # t_node = TemplateNode._branch_new_scene(self, t_branch=t + 1)
            # # self.add_template_node(t_node)
            scene_prop_feasible, self.scene_trans_feasible[t], tmp_reachset_prop = \
                self._propagate_reachsets_once(initial_t=t,
                                               scene_id_prop=scene_id_prop,
                                               scene_trans_check=scene_ids_trans_check)

            if not scene_prop_feasible:
                break

            self.add_time_step(next_t, scene_id_prop, tmp_reachset_prop)
            if self.time_max == self.con_sys.conf.t_f:
                # n_verts = np.sum(r.poly_reach.n_vertices() for tt, r_a in self.reachsets.items() for r in r_a.values() if t!= self.time_max)
                if (self.con_sys.conf.max_vertices, self.con_sys.conf.min_vertices) != (None, None):
                    self.simplify_reachset_vertices(self.time_max,
                                                    self.con_sys.conf.max_vertices,
                                                    self.con_sys.conf.min_vertices,
                                                    self.con_sys.conf.max_delta_dist)
                self.backpropagate_reachsets(simplify=True)
                # n_verts_after = np.sum(
                #     r.poly_reach.n_vertices() for tt, r_a in self.reachsets.items() for r in r_a.values() if
                #     t != self.time_max)
                # print("BEF/AFT:", n_verts, n_verts_after)

    """reachability analysis"""

    def simplify_reachset_vertices(self, t, max_vertices, min_vertices=3, max_delta_dist=0.03):
        return
        for a, reachset in self.reachsets[t].items():
            # print("N_VERT_BEFORE", reachset.poly_reach.n_vertices())
            # plt.figure()
            # draw_polyh(reachset)
            reachset.poly_reach.simplify(max_delta_dist, max_vertices, min_vertices)
            # draw_polyh(reachset, ls='--', draw_vertices=False, c="r")
            # print("N_VERT_AFTER", reachset.poly_reach.n_vertices())
            # plt.draw()
            # plt.show(block=True)
            # print("----")

    def _propagate_reachsets_once(self, initial_t: int,
                                  scene_id_prop: int,
                                  scene_trans_check: Union[None, Iterable[int]] = None) \
            -> Tuple[bool, Set[int], Dict[int, ReachIntCC]]:

        # scene_id_tmp = scenario_node.scene_id_trace[initial_t]
        # propagate current reachset
        tmp_reachset_prop = dict()
        for actor_id, reachset_a in self.reachsets[initial_t].items():
            tmp_reachset_prop[actor_id] = ReachIntCC.propagate(reachset_a)

        self.con_sys.apply_non_reversing_constraints(self.reachsets[initial_t], tmp_reachset_prop)

        # check which scene transitions are possible
        scene_trans_feasible = set()
        if self.scene_durations[scene_id_prop] > \
                self.con_sys.scenario_template.scenes[scene_id_prop].duration_range_int(self.con_sys.conf.dt).start \
                and scene_trans_check is not None:
            for scene_id_next in scene_trans_check:
                if scene_id_next is scene_id_prop:
                    continue
                feasible, reachsets_tmp = self.con_sys.check_scene_feasibility(tmp_reachset_prop,
                                                                               scene_id=scene_id_next)
                if feasible:
                    scene_trans_feasible.add(scene_id_next)
                    # reachsets_prop[]

        for actor_id in tmp_reachset_prop:
            # consider constant intervals
            pos_interval = self.con_sys.get_constant_bounds(scene_id=scene_id_prop, actor_id=actor_id,
                                                            ctype=ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION)
            tmp_reachset_prop[actor_id].intersect_x_interval(pos_interval)
            vel_interval = self.con_sys.get_constant_bounds(scene_id=scene_id_prop, actor_id=actor_id,
                                                            ctype=ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY)
            tmp_reachset_prop[actor_id].intersect_y_interval(vel_interval)

        # apply all constraints
        scene_id_prop_feasible = self.con_sys.apply_constraints(tmp_reachset_prop, scene_id_prop,
                                                                frozenset({
                                                                    ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION,
                                                                    ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY}))
        if scene_id_prop_feasible:
            scene_trans_feasible.add(scene_id_prop)

        return scene_id_prop_feasible, scene_trans_feasible, tmp_reachset_prop

    # def find_children(self,
    #                   t_dist: str = "uniform",
    #                   num_samples: int = 1):
    #     scene_sequence = self.node_u.scene_sequence
    #     if self.current_scene == scene_sequence[0]:
    #         s0 = scene_sequence[0]
    #         s_id_trans = (scene_sequence[1])
    #         # for t_node in self.scene_sequence2template_nodes[(s0,)]:
    #         self._propagate_reachsets(scene_id_prop=s0, scene_ids_trans_check={s_id_trans})
    #
    #     for i_s, s_id in enumerate(scene_sequence[:-1]):
    #         sq_tmp = tuple(scene_sequence[:i_s + 1])
    #         s_id_prop = scene_sequence[i_s + 1]
    #         s_id_trans = {scene_sequence[i_s + 2]} if i_s < len(scene_sequence) - 2 else None
    #         # s_id_trans = scene_sequence[i_s + 2] if i_s < len(scene_sequence) - 2 else None
    #         # template_nodes = self.scene_sequence2template_nodes[sq_tmp]
    #         del_nodes = []
    #         for t_node in template_nodes:
    #             # in each iteration, select transition time to next scene and propagation from there
    #             trans_interval = t_node.trans_interval(s_id_prop)
    #             trans_interval = self._correct_interval(trans_interval, scene_sequence, t_node)
    #             if trans_interval is None:
    #                 del_nodes.append(t_node)
    #                 continue
    #             for i_sample in range(num_samples):
    #                 if trans_interval.start != trans_interval.end:
    #                     if t_dist == "uniform":
    #                         t_branch = np.random.randint(trans_interval.start, trans_interval.end)
    #                     else:
    #                         raise NotImplementedError
    #                 else:
    #                     t_branch = trans_interval.start
    #
    #                 self._propagate_reachsets(t_node.node_id, scene_ids_trans_check=s_id_trans,
    #                                           consider_scene_max_time=True if s_id_trans is not None else False)
    #
    #         for t_node in reversed(del_nodes):
    #             del t_node
    #
    #     self.backpropagate_reachsets()
    #     return self.scene_sequence2template_nodes[scene_sequence]

    def backpropagate_reachsets(self, init_t: int = None, simplify=False):
        if init_t is None:
            init_t = self.time_max

        for t in range(init_t, 0, -1):
            for a in self.reachsets[t]:
                self.reachsets[t][a].backpropagate(reachset_pred=self.reachsets[t - 1][a])
            if simplify and (self.con_sys.conf.max_vertices, self.con_sys.conf.min_vertices) != (None, None):
                self.simplify_reachset_vertices(t - 1,
                                                self.con_sys.conf.max_vertices,
                                                self.con_sys.conf.min_vertices,
                                                self.con_sys.conf.max_delta_dist)
            self.con_sys.apply_constraints(self.reachsets[t - 1], self.scene_id_trace[t - 1],
                                           ctypes=frozenset([ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION,
                                                             ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY]),
                                           reachsets_next=self.reachsets[t + 1] if t + 1 in self.reachsets else None)

    def _correct_interval(self, interval: Interval, scene_sequence):
        t_required_min = sum([self.con_sys.scenario_template.scenes[s].duration_range_int(self.con_sys.conf.dt).start
                              for s in self.scene_sequence if s not in self.scene_id_seq(self.time_max)])
        interval.end = min(interval.end, self.con_sys.conf.t_f - t_required_min)
        return interval

    def __str__(self):
        return super(TemplateNode, self).__str__() + f"durations: {self.scene_durations}, id: {self.node_id}"

    def prop_string(self, decimals: int):
        return f"d{'|'.join([str(s) for s in self.value])}"


class SamplingOrderNode(HierarchicalScenarioNode):
    """Defines the order in which Longitudinal nodes are sampled"""
    """MCTS functions"""

    def simulate(self, mcts, return_level=None) -> MCTSNode:
        # try:
        # logger.warning(f"leaf.simulate {self.__class__.__name__}")
        children = self.find_children()
        child = self.create_child_from_value(random.uniform(children.start, children.end))
        if child.return_level_reached(return_level):
            return child
        else:
            return child.simulate(mcts, return_level)
        # except TemplateComplianceError:
        #     return self

    def reward(self):
        """in case the first child is already not template compliant"""
        return 0.5

    def find_children(self):
        t = 0 if self.node_u.con_sys.conf.sampling_direction == SamplingDirection.FORWARD else self.node_u.time_max
        return self.node_u.reachsets[t][self.sampling_order[0]].int_x

    def create_child_from_value(self, value):
        """
        :param value: initial long. position
        :return:
        """
        return LongitudinalNode.init_from_order_node(init_pos=value, order_node=self)

    """HierarchicalScenarioNode node functions"""
    hierarchy = 3

    @property
    def value(self):
        return self.sampling_order

    @property
    def node_u(self) -> TemplateNode:
        return self._node_u

    @node_u.setter
    def node_u(self, node_u):
        self.add_node_u(node_u)

    @property
    def sequence_node(self):
        return self.node_u.node_init.node_u

    @property
    def reachsets(self):
        return self.node_u.reachsets

    def __init__(self, node_u: Union[None, "HierarchicalScenarioNode"],
                 nodes_l: Union[List["HierarchicalScenarioNode"], None],
                 sampling_order: Tuple[int, ...],
                 node_id: int = None
                 ):
        super().__init__(node_u, nodes_l, node_id)
        # store the lateral trajectory for reuse by ego vehicle planner
        self._lateral_trajectory = None
        self.sampling_order = sampling_order

    @staticmethod
    def possible_sampling_orders(actors: Set[int], ego_ids: Set[int]) -> List[Tuple[int]]:
        """Returns all possible permutations of sampling orders with ego vehicles first."""
        # TODO just use one sampling order
        return [tuple(ego_ids) + order
                for order in list(itertools.permutations(tuple(set(actors) - ego_ids)))][:1]

    @classmethod
    def init_from_template_node(cls, sampling_order, template_node: TemplateNode):
        return cls(node_u=template_node, sampling_order=sampling_order, nodes_l=None)

    def __str__(self):
        return super(type(self), self).__str__() + f"order: {self.sampling_order}, id: {self.node_id}"

    def prop_string(self, decimals: int):
        return f"o{'|'.join([str(s) for s in self.value])}"


class LongitudinalNode(HierarchicalScenarioNode):
    hierarchy = 4
    """
    MCTSNode functions
    """

    def find_children(self) -> Union[Interval, List[str], List[tuple]]:
        assert self._is_terminal is False
        if self.current_actor is not None:
            state = None
            if self.time_fixed > -1:
                # nominal case: acceleration bounds
                lb, ub, state = self.reachsets[self.time_fixed + 1][self.current_actor] \
                    .get_feasible_acceleration_from_state(self.trajectories.get_value(self.current_actor,
                                                                                      self.time_fixed,
                                                                                      ST.lon_s),
                                                          self.trajectories.get_value(self.current_actor,
                                                                                      self.time_fixed,
                                                                                      ST.lon_v),
                                                          self.con_sys.conf.sampling_direction)
            # special cases for initial time step:
            elif np.isnan(self.x_tmp[0, 0]):
                # tag = "pos"
                lb = self.reachsets[self.time_fixed + 1][self.current_actor] \
                    .min_x
                ub = self.reachsets[self.time_fixed + 1][self.current_actor] \
                    .max_x
            elif np.isnan(self.x_tmp[0, 1]):
                # tag = "vel"
                lb, ub = self.reachsets[self.time_fixed + 1][self.current_actor] \
                    .poly_reach.get_y_bounds_at_x(self.x_tmp[0, 0])
                if ub is None:
                    raise FeasibilityError(node=self)
            else:
                raise NotImplementedError

            if state is None:
                return Interval(lb, ub)
            else:
                return [("state", state, lb)]
        else:
            return ["lat"]

    def find_children_debug(self) -> Union[Interval, List[str], List[tuple]]:
        assert self._is_terminal is False
        logger.info("tick 1")
        logger.info(f"curreactor: {self.current_actor is not None:}")
        if self.current_actor is not None:
            logger.info("tick 2")
            state = None
            if self.time_fixed > -1:
                logger.info("self.time_fixed > -1:")
                # nominal case: acceleration bounds
                lb, ub, state = self.reachsets[self.time_fixed + 1][self.current_actor] \
                    .get_feasible_acceleration_from_state(self.trajectories.get_value(self.current_actor,
                                                                                      self.time_fixed,
                                                                                      ST.lon_s),
                                                          self.trajectories.get_value(self.current_actor,
                                                                                      self.time_fixed,
                                                                                      ST.lon_v),
                                                          self.con_sys.conf.sampling_direction)
            # special cases for initial time step:
            elif np.isnan(self.x_tmp[0, 0]):
                logger.info("np.isnan(self.x_tmp[0, 0])")
                # tag = "pos"
                lb = self.reachsets[self.time_fixed + 1][self.current_actor] \
                    .min_x
                ub = self.reachsets[self.time_fixed + 1][self.current_actor] \
                    .max_x
            elif np.isnan(self.x_tmp[0, 1]):
                logger.info("self.x_tmp[0, 1]")
                logger.info(f"x_tmp:{self.x_tmp}")
                logger.info(f"self.time_fixed + 1:{self.time_fixed + 1}")
                logger.info(f"reachset x bounds: {self.reachsets[self.time_fixed + 1][self.current_actor].min_max_x}")
                logger.info(f"reachset y bounds: {self.reachsets[self.time_fixed + 1][self.current_actor].min_max_y}")
                # tag = "vel"
                lb, ub = self.reachsets[self.time_fixed + 1][self.current_actor] \
                    .poly_reach.get_y_bounds_at_x(self.x_tmp[0, 0])
            else:
                logger.info("tick 3")
                raise NotImplementedError
            logger.info("tick 4")
            if state is None:
                logger.info("tick 5")
                return Interval(lb, ub)
            else:
                logger.info("tick 6")
                return [("state", state, lb)]
        else:
            logger.info("tick 7")
            return ["lat"]

    def create_child_from_value(self, value):
        if isinstance(value, (np.floating, float)):
            return LongitudinalNode.init_from_acceleration(acceleration=value, prev_node=self)
        elif value == "lat":
            return ConcretizedNode.init_from_longitudinal(self)
        elif type(value) == tuple:  # == state, acceleration (only a single state possible)
            return LongitudinalNode.init_from_acceleration(acceleration=value[2], prev_node=self,
                                                           next_state=value[1])
        else:
            raise ValueError(f"Unexpected value {value} of type {type(value)}")

    @property
    def ego_planner(self) -> Planner:
        return self.node_init.node_u.sequence_node.ego_planner

    def get_init_planner_states(self, t0: int = None) -> TrajData:
        """
        Get initial states of all actors for trajectory planner
        :param t0:
        :return:
        """

        if t0 is None:
            t0 = self.time_fixed
        else:
            assert t0 <= self.time_fixed

        if self.lateral_trajectory is None:
            self.con_sys.conf.use_ego_planner = False
            trials = 0
            while trials < self.con_sys.conf.trials:
                try:
                    node = self.simulate(mcts=None)
                    del node
                except:
                    trials += 1
                    if trials >= self.con_sys.conf.trials:
                        self.con_sys.conf.use_ego_planner = True
                        raise FeasibilityError
                    continue
                break
            self.con_sys.conf.use_ego_planner = True
        # else:
        #     logger.info("use stored lat traj")

        if self.time_fixed == 0:
            self.trajectories.set_value(0.0, self.current_actor, ST.lon_a, 0)
        return TrajData.combine_data_at_time(self.trajectories, self.lateral_trajectory,
                                             # only interested in lon traj, apart from ego vehicle:
                                             slots_1=TrajSlotType.CURVILINEAR,
                                             slots_2=self.lateral_trajectory.slot_type,
                                             combined_slot_type=TrajSlotType.CURVILINEAR, time_step=t0,
                                             with_ego2=True if self.time_fixed <= 0 else False)

    def _plan_ego_step(self, t0=None, apply=True, debug_plotting=True):
        """
        Plans ego trajectory for next time step
        :param t0:
        :param apply: applies the planned state, otherwise
        :return:
        """
        # ensure there is already lateral data for the prediction by performing a simulation with ego planner
        if t0 is None:
            t0 = self.time_fixed
        else:
            assert t0 <= self.time_fixed
        init_states = self.get_init_planner_states(t0=t0)
        try:
            try:
                state_lon, state_lat = self.ego_planner.plan_next(init_states, init_time_step=self.time_fixed)
                self.con_sys.ego_monitor.check_all(state_lon, state_lat,
                                                   self.reachsets[self.time_fixed + 1][self.current_actor],
                                                   self.scene_id_trace[self.time_fixed + 1],
                                                   self.sequence_node.scene_sequence, self)
            except EgoPlannerNotFoundError:
                if self.con_sys.ego_monitor.check_failure(self.scene_id_trace[self.time_fixed + 1],
                                                          self.sequence_node.scene_sequence, node=self):
                    raise FailureCriterionError(node=self)
                else:
                    raise EgoPlannerNotFoundError(node=self)
        except (EgoPlannerNotFoundError, FailureCriterionError) as err:
            if type(err) == FailureCriterionError:
                lat_bounds = self.con_sys.ego_monitor.scenario_template.get_lane_bounds_lat_at_lon(
                    self.trajectories.get_value(self.current_actor, self.time_fixed, StateType.lon_s),
                    self.scene_id_trace[self.time_fixed + 1], self.current_actor, self.sequence_node.scene_sequence)
                logger.warning(
                    f"3X-lateral bounds at failure:{lat_bounds}, scene_id: {self.scene_id_trace[self.time_fixed + 1]}, seq: {self.sequence_node.scene_sequence}")
            if debug_plotting:
                scenario = self.get_cr_scenario()
                logger.info(f"write failure video to {self.con_sys.conf.failure_vid_path}")
                MPRenderer().create_video(
                    [scenario],
                    file_path=os.path.join(self.con_sys.conf.failure_vid_path,
                                           f"fail_t{t0}_{random.randint(0, 100000)}.mp4"),
                    delta_time_steps=2,
                    dt=100,
                    draw_params={"axis_visible": False,
                                 "dynamic_obstacle": {"draw_icon": True, "show_label": True, "draw_shape": False}}
                )
            raise err

        # if t0>=30:
        #     scenario = self.get_cr_scenario()
        #     logger.info(
        #         f"write failure video to {self.con_sys.conf.failure_vid_path}")
        #     MPRenderer().create_video(
        #         [scenario],
        #         file_path=os.path.join(self.con_sys.conf.failure_vid_path,
        #                                f"fail_t{t0}_{random.randint(0, 100000)}.mp4"),
        #         delta_time_steps=2,
        #         dt=100,
        #         draw_params={"axis_visible": False,
        #                      "dynamic_obstacle": {"draw_icon": True, "show_label": True, "draw_shape": False}}
        #     )
        # finally:
        #     raise
        # if debug_plotting and t0 >= 15 and self.time_fixed > 30:
        #     print("PLOTTS")
        #     scenario = self.get_cr_scenario()
        #     rnd = MPRenderer().create_video([scenario],
        #                                     delta_time_steps=2,
        #                                     dt=100,
        #                                     draw_params={"axis_visible": False,
        #                                             "dynamic_obstacle": {"draw_icon": True,"show_label":True,"draw_shape":False}}
        #                                     )
        # vis_scenarios([scenario], t0, loops=3, dt_frame=70, frame_steps=1,
        #               title="EGO PLANNER FAILURE!", trajs={})
        # else:
        #     raise EgoPlannerNotFoundError(f"failed already at step {t0}")
        # raise EgoPlannerNotFoundError
        if self.con_sys.conf.debug_videos_planning_cycles is True:
            PlannerResult(self, self.ego_planner).visualize_planning_cycle(self.time_fixed, plan=False)

        if apply is True:
            assert t0 == self.time_fixed
            # already set ego's lateral trajectory, since we have it anyway
            self.trajectories.set_values(state_lat, self.current_actor,
                                         (ST.lat_d, ST.lat_v, ST.lat_a), self.time_fixed + 1)
            try:
                self.set_state(state_lon[2], state_lon[:2])
            except FeasibilityError:
                raise TemplateComplianceError

    def find_random_child(self, children: Union[Interval, np.ndarray] = None) \
            -> Union["LongitudinalNode", "ConcretizedNode"]:
        if children is None:
            children = self.find_children()

        # if type(children) is Interval and (children.start is None or children.end is None):
        #     # fix numerical issues
        #     buffer = self.x_tmp[0, 0]
        #     self.x_tmp[0, 0] = self.x_tmp[0, 0]
        #     children = self.find_children()
        #     if type(children) is Interval and children.start is None or children.end is None:
        #         self.x_tmp[0, 0] = buffer
        #         if type(children) is Interval and children.start is None or children.end is None:
        #             raise TemplateComplianceError

        if type(children) is Interval:
            value = self.con_sys.conf.long_sampler(children.start, children.end)
        else:
            value = children[0]
        return self.create_child_from_value(value)

    @property
    def value(self):
        return self.latest_input

    def reward(self):
        if self.is_falsifying:
            return 5 * self.time_max
        else:
            if self.lateral_trajectory is not None:
                trajectories = TrajData.combine_data(self.trajectories, self.lateral_trajectory,
                                                     slots_2=self.lateral_trajectory.slot_type,
                                                     with_ego2=False if self.time_fixed > 0 else True)
                ttc = self.con_sys.conf.criticality_metric.evaluate(trajectories, self.node_init.con_sys.conf)
                # revert to metric where 10 is best
                ttc = max(10.0 - ttc, 0.0)
            else:
                ttc = 0.0
            logger.info(f"TTC metric: {ttc}")

            return self.time_fixed + 1.5 * ttc

    def reachset_size(self):
        """Size of remaining reachsets"""
        # TODO try alternatives, e.g. divide by initial reachset
        size = 0.0
        for t in range(self.time_fixed, self.time_max):
            for a, reachset in self.reachsets[t].items():
                size += reachset.dx * reachset.dy

        return size

    @property
    def is_terminal(self):
        return self._is_terminal

    """
    Stores reachable sets and scene id history for one particular scenario concretization. Reachsets get fixed in the
    order of actors defined by sampling order of timesteps defined by conf.sampling_order.
    """

    @property
    def node_u(self) -> SamplingOrderNode:
        return self._node_u

    @node_u.setter
    def node_u(self, node_u):
        self.add_node_u(node_u)

    @property
    def template_reachsets(self) -> Dict[int, Dict[int, ReachIntCC]]:
        return self.node_u.node_u.reachsets

    @property
    def scene_id_trace(self):
        return self.node_init.node_u.node_u.scene_id_trace

    @property
    def time_max(self):
        return self.node_init.node_u.node_u.time_max

    @property
    def scene_trans_feasible(self):
        return self.node_init.node_u.node_u.scene_trans_feasible

    @property
    def con_sys(self) -> ConstraintSystem:
        return self.node_init.node_u.node_u.con_sys

    @property
    def sequence_node(self) -> SequenceNode:
        return self.node_init.node_u.node_u

    @property
    def sampling_order_node(self):
        return self.node_init.node_u

    @property
    def lateral_trajectory(self) -> Optional[TrajData]:
        return self.node_init.node_u._lateral_trajectory

    @lateral_trajectory.setter
    def lateral_trajectory(self, lateral_trajectory: TrajData):
        self.node_init.node_u._lateral_trajectory = lateral_trajectory

    @property
    def time_fixed(self) -> int:
        return self._time_fixed

    @time_fixed.setter
    def time_fixed(self, _):
        raise ValueError

    @property
    def current_state(self):
        return self.trajectories.get_state(self.time_fixed, self.current_actor, [ST.lon_s, ST.lon_v])

    def set_state(self, input: float, state: Union[None, np.ndarray]):
        self.latest_input = input
        # self._time_fixed += 1
        if state is None:
            if self._time_fixed >= 0:
                self.x_tmp[:] = \
                    self.con_sys.conf.integrator.integrate_forward(
                        self.trajectories.get_value(self.current_actor, self.time_fixed, ST.lon_s),
                        self.trajectories.get_value(self.current_actor, self.time_fixed, ST.lon_v),
                        a=input)
                # self.reachsets[self.time_fixed][self.current_actor].set_point_with_tol(self.x_tmp[self.time_fixed, 0],
                #                                                                       self.x_tmp[self.time_fixed, 1])
            # at initial time step, we need to sample position and velocity differently:
            elif np.isnan(self.x_tmp[0, 0]):
                self.x_tmp[0, 0] = input
            elif np.isnan(self.x_tmp[0, 1]):
                self.x_tmp[0, 1] = input
            else:
                raise RuntimeError(f"time fixed=={self.time_fixed}, but both initial states initialized:"
                                   f"{self.x_tmp}")
        else:
            self.x_tmp[:] = state

        # print("sampled state:",self.x_tmp[:])
        if self._time_fixed >= 0:
            self.set_input(input, self.time_fixed)

        if not np.isnan(self.x_tmp[0, 1]):
            self.reachsets[self.time_fixed + 1][self.current_actor].set_point_with_tol(self.x_tmp[0, 0],
                                                                                       self.x_tmp[0, 1])
        elif not np.isnan(self.x_tmp[0, 0]):
            self.reachsets[self.time_fixed + 1][self.current_actor].set_pos_with_tol(self.x_tmp[0, 0])
        else:
            raise NotImplementedError("?")
        # TODO: handle apply non-reversing properly
        # feasible = self.con_sys.apply_constraints(reachsets=self.reachsets[self.time_fixed],
        #                                                           scene_id=self.scene_id_trace[self.time_fixed],
        #                                                           ctype=[
        #                                                               ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION,
        #                                                               ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY],
        #                                                           dbg_plot=False)
        # if not feasible:
        #     raise FeasibilityError
        if self.time_fixed != -1 and np.random.uniform(0, 1) > 0.3:
            t_end = min(self.time_fixed + 15, self.con_sys.conf.t_f)
        else:
            t_end = self.con_sys.conf.t_f

        t_begin = max(self.time_fixed, 0)

        if self.con_sys.conf.sampling_direction == SamplingDirection.FORWARD:
            self.repropagate_all(t_begin, t_end)
            self.backpropagate_all(t_begin, t_end)
            # self.repropagate_all(t_begin, t_end)
        else:
            self.backpropagate_all(t_begin, t_end - 1)
            self.repropagate_all(t_begin, t_end)

        self.trajectories.set_values(self.x_tmp, self.current_actor, (ST.lon_s, ST.lon_v), time=self.time_fixed + 1)
        self.current_actor, self._time_fixed = self._next_actor()

        # if self.time_fixed == self.con_sys.conf.t_f:
        #     self._time_fixed = -1
        #     self._reset_x_tmp()

    def repropagate_all(self, t_0, t_f):
        for t in range(t_0, t_f):
            feasible = self.con_sys.apply_constraints(self.reachsets[t],  # tt +1
                                                      self.scene_id_trace[t],
                                                      frozenset({ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION,
                                                                 ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY}),
                                                      reachsets_prev=self.reachsets[
                                                          t - 1] if t - 1 in self.reachsets else None,
                                                      dbg_plot=False)
            if not feasible:
                logger.info(f"Backprop not feasible at tt {t} for t {t}!")
                if self.con_sys.conf.plot_debug is True:
                    logger.warning("Create debug plot!")
                    self.plot_reachsets_pos(t0=t_0, tf=t_f)
                    plt.show(block=True)

                raise FeasibilityError("Backprop not feasible at tt {t} for t {t}!")

            for a_tmp, r_a in self.reachsets[t].items():
                if t < self.time_fixed:
                    continue

                feasible = r_a.propagate_repeat(reachset_next=self.reachsets[t + 1][a_tmp], tt=t_0, box_prop=True,
                                                force_plot=False if self.con_sys.conf.plot_debug else False,
                                                overapproximative=False)

                if not feasible:
                    logger. \
                        warning(f"Reprop not feasible at tt {t}, actor {a_tmp} for t {t}!")
                    raise FeasibilityError(f"Re-prop not feasible at tt {t}, t {t}, actor {a_tmp}!")

        feasible = self.con_sys.apply_constraints(self.reachsets[t + 1],  # tt +1
                                                  self.scene_id_trace[t],
                                                  frozenset({ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION,
                                                             ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY}),
                                                  reachsets_prev=self.reachsets[
                                                      t] if t in self.reachsets else None,
                                                  dbg_plot=False)

    def backpropagate_all(self, t_0, t_f):
        for t in range(t_f, t_0, -1):
            for a_tmp, r_a in self.reachsets[t].items():
                if t < self.time_fixed:
                    continue
                feasible = r_a.backpropagate(reachset_pred=self.reachsets[t - 1][a_tmp],
                                             force_plot=False if self.con_sys.conf.plot_debug else False,
                                             tt=t, overapproximative=False)
                if not feasible:
                    logger.info(f"Backprop not feasible at tt {t}, actor {a_tmp} for t {t}!")
                    raise FeasibilityError(f"Back-prop not feasible at tt {t}, t {t}, actor {a_tmp}!")

        # TODO: might be required again, but seems like having no benefit + expensive
        # feasible = self.con_sys.apply_constraints(self.reachsets[t],  # tt +1
        #                                           self.scene_id_trace[t],
        #                                           {ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION,
        #                                            ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY}),
        #                                           reachsets_prev=self.reachsets[
        #                                               t] if t in self.reachsets else None,
        #                                           dbg_plot=True)
        if not feasible:
            logger.info(f"Backprop not feasible at tt {t}, actor or t {t}!")
            raise FeasibilityError(f"Back-prop not feasible at tt {t}, t {t}!")

    def __init__(self,
                 node_u: Union[SamplingOrderNode, "LongitudinalNode"],
                 nodes_l=None,
                 node_id: Optional[int] = None,
                 trajectories: Optional[TrajData] = None,
                 next_state: np.ndarray = None,
                 acceleration: float = None
                 ):
        self.equal_hierarchy = True if type(node_u) == LongitudinalNode else False
        # START debug utils
        self._actor_colors = None
        # END debug utils
        self._is_terminal = False
        super(LongitudinalNode, self).__init__(node_u=node_u, nodes_l=nodes_l, node_id=node_id)
        self.current_actor = None
        if type(self.node_u) == SamplingOrderNode:
            self.node_init: LongitudinalNode = self
            if self.con_sys.conf.sampling_direction is SamplingDirection.FORWARD:
                self._time_fixed = -1
            elif self.con_sys.conf.sampling_direction is SamplingDirection.BACKWARD:
                self._time_fixed = self.node_u.node_u.time_max
            # init trajectory of first actor
            if self.con_sys.conf.sampling_direction is SamplingDirection.FORWARD:
                self._actor_iterator = \
                    CycleActorGenerator(self.node_init.node_u.sampling_order, self.con_sys.conf.t_f)
            else:
                self._actor_iterator = \
                    CycleActorGeneratorBackward(self.node_init.node_u.sampling_order, self.con_sys.conf.t_f)
            self._reset_x_tmp()
            self.current_actor, self._time_fixed = self._next_actor(initalize=True)
            self.latest_input = None
        else:
            self.node_init: LongitudinalNode = self.node_u.node_init
            self._time_fixed = deepcopy(node_u._time_fixed)
            self.x_tmp = deepcopy(node_u.x_tmp)
            self._actor_iterator = deepcopy(node_u._actor_iterator)
            self.current_actor = deepcopy(node_u.current_actor)
            self.latest_input = deepcopy(node_u.latest_input)

        if trajectories is None:
            # object for storing trajectories
            self.trajectories: TrajData = \
                TrajData.init_curvilinear(time_steps=self.time_max + 1,
                                          actor_ids=self.con_sys.scenario_template.actors.keys(),
                                          dt=self.con_sys.conf.dt,
                                          ego_id=self.con_sys.scenario_template.ego_actors[0], init_time_step=0)
        else:
            self.trajectories = deepcopy(trajectories)

        # reachsets[times_step][actor_id] = reachset
        self.reachsets: Dict[int, Dict[int, ReachIntCC]] = deepcopy(node_u.reachsets)
        self.lon_acceleration: Dict[int, Dict[int, float]] = defaultdict(dict)

        # self.reachsets_presampling: Dict[int, Dict[int, ReachIntCC]] = defaultdict(dict)

        if acceleration is not None:
            self.set_state(acceleration, next_state)

    @classmethod
    def init_from_order_node(cls, init_pos: float, order_node: SamplingOrderNode):
        node = cls(node_u=order_node)
        node.latest_input = init_pos
        node.x_tmp[0, 0] = init_pos
        return node

    @classmethod
    def init_from_acceleration(cls, acceleration: float, prev_node: "LongitudinalNode", next_state: np.ndarray = None):
        return cls(node_u=prev_node,
                   trajectories=copy(prev_node.trajectories),
                   next_state=next_state,
                   acceleration=acceleration)

    def simulate(self, mcts: Optional[MCTS], return_level=None):
        # node = mcts.get_random_child(self)
        logger.debug(f"leaf.simulate {self.__class__.__name__}")
        tmp: Union[LongitudinalNode, ConcretizedNode, None] = self.find_random_child()
        if tmp is None:
            logger.debug(f"didn find children!")
            return self

        logger.debug(f"looking for children {self.__class__.__name__}")
        children = tmp.find_children()
        logger.debug(f"children type {type(children)}")
        _iter_counter = 0
        if tmp.hierarchy == self.hierarchy:
            while children != ["lat"]:
                logger.debug(f"next step simulate {self.__class__.__name__}")
                _iter_counter += 1
                if type(children) is Interval:
                    if children.start is None:
                        tmp._is_terminal = True
                        mcts.log.info(f"node {tmp.node_id} not compliant at t {tmp.time_fixed}")
                        return tmp
                    a = self.con_sys.conf.long_sampler(children.start, children.end)
                    try:
                        tmp.set_state(a, state=None)
                    except TemplateComplianceError:
                        tmp._is_terminal = True
                        mcts.log.info(f"node {tmp.node_id} not compliant at t {tmp.time_fixed}")
                        # raise TemplateComplianceError
                        return tmp
                    except EgoPlannerNotFoundError:
                        tmp._is_terminal = True
                        tmp.is_falsifying = False
                        mcts.log.info(f"Planner failure found {tmp.node_id} at t {tmp.time_fixed}")
                        # raise TemplateComplianceError
                        return tmp
                elif type(children) is not str:
                    logger. \
                        debug(f"CORRECTED node at t={tmp.time_fixed if hasattr(tmp, 'time_fixed') else str(tmp)}")
                    # acceleration and corrected state instead of acceleration interval
                    try:
                        tmp.set_state(children[0][2], state=children[0][1])
                    except TemplateComplianceError:
                        tmp._is_terminal = True
                        mcts.log.info(f"node {tmp.node_id} not compliant at t {tmp.time_fixed}")
                        return tmp
                else:
                    raise RuntimeError

                logger.debug(f"looking for NEXT children {self.__class__.__name__}")
                children = tmp.find_children()

            if self.return_level_reached(return_level):
                logger.debug(f"reached return level!")
                return tmp
            else:
                return ConcretizedNode(tmp).simulate(mcts, return_level)
        else:
            logger.debug(f"reached state {tmp.hierarchy}, {self.hierarchy} with class {tmp.__class__.__name__}")
            return tmp.simulate(mcts, return_level)

    def sample_init_state(self, actor_id: int, x0=None):
        t = 0
        state = np.empty([1, 2])
        if x0 is None:
            init_x = self.reachsets[t][actor_id].int_x
            state[0, 0] = self.con_sys.conf.init_pos_sampler(init_x[0], init_x[1])
        else:
            state[0, 0] = x0
        init_y = self.reachsets[t][actor_id].poly_reach.get_y_bounds_at_x(state[0, 0])
        state[0, 1] = self.con_sys.conf.init_vel_sampler(init_y[0], init_y[1])
        return state

    def _reset_x_tmp(self):
        self.x_tmp = np.empty([1, 2])
        self.x_tmp[:] = np.nan

    def _next_actor(self, initalize=False):
        """
        Return next actor and plans ego vehicles state if next actor is ego
        :param initalize:
        :return:
        """
        if not np.isnan(self.x_tmp[0, 1]) or initalize is True:
            self._reset_x_tmp()
            self.current_actor, self._time_fixed = next(self._actor_iterator)
            if self.con_sys.conf.use_ego_planner is True \
                    and self.current_actor in self.con_sys.scenario_template.ego_actors and self._time_fixed >= 0:
                self._plan_ego_step(debug_plotting=self.con_sys.conf.debug_videos_planning_failures)

        return self.current_actor, self._time_fixed

    @property
    def prev_actor(self) -> int:
        return self._actor_iterator.prev_actor

    def set_input(self, input: float, t: int):
        if self.current_actor in self.con_sys.scenario_template.ego_actors and t < self.time_max - 1:
            t = t + 1
        self.trajectories.set_value(input, self.current_actor, slot=ST.lon_a, time=t)

    def reward_log(self, node_stats):
        if node_stats[NodeStatType.falsifying] is False:
            node_stats[NodeStatType.trajectories] = \
                self.trajectories.get_data_view_by_slots(TrajSlotType.CURVILINEAR_LON.value, with_ego=True)
        else:
            node_stats[NodeStatType.trajectories] = self.get_complete_trajectory()
            node_stats[NodeStatType.scenario] = self.get_cr_scenario(raise_error=False)

    def __del__(self):
        if hasattr(self, "reachsets"):
            for t, r in self.reachsets.items():
                for a, reachset in r.items():
                    del reachset.poly_reach

        super(LongitudinalNode, self).__del__()

    """Helpers for debugging"""

    def plot_reachsets_pos(self, t0: int, tf: int = None, actor_ids: Union[int, List[int]] = None,
                           figure="new", plot_next_feasibility=True, show_reachsets: Optional[str] = None, fill=False,
                           xlim=None):
        """
        :param t0:
        :param tf:
        :param actor_ids:
        :param figure:
        :param plot_next_feasibility:
        :param show_reachsets: "presample_reachset" plots reachsets before sample (after TemplateNode)
        :param fill: fills sets with color instead of plotting intervals only
        :return:
        """
        reachsets = self.reachsets
        dt = self.con_sys.conf.dt
        if tf is None:
            tf = t0 + 1

        if actor_ids is None:
            actor_ids = reachsets[t0].keys()
        elif isinstance(actor_ids, int):
            actor_ids = [actor_ids]

        if figure == "new":
            f = plt.figure()
            ax = plt.gca()
        elif isinstance(figure, mpl.figure.Figure):
            f = figure
            plt.figure(figure.number)
            ax = plt.gca()
        elif isinstance(figure, mpl.axes.Axes):
            if isinstance(figure, mpl.axes.SubplotBase):
                f = plt.gcf()
                ax = figure
            else:
                f, ax = plt.figure(figure.number)
        else:
            raise ValueError()

        n_a = len(self.node_init.node_u.sampling_order)
        min_x = np.min([r.min_x for t in range(t0, tf) for r in reachsets[t].values()])
        max_x = np.min([r.max_x for t in range(t0, tf) for r in reachsets[t].values()])

        if fill is False:
            for t in range(t0, tf):
                for a in actor_ids:
                    reachset = reachsets[t][a]
                    self.plot_reachset(t, reachset, ax, a, show_reachsets)
                    if t + 1 < tf:
                        ax.plot([reachset.min_x, reachsets[t + 1][a].min_x], [dt * t, dt * (t + 1)],
                                color=self.actor_colors[a], zorder=10, alpha=0.2)
                        ax.plot([reachset.max_x, reachsets[t + 1][a].max_x], [dt * t, dt * (t + 1)],
                                color=self.actor_colors[a], zorder=10, alpha=0.2)

                if plot_next_feasibility:
                    i = 0
                    for next_scene in self.scene_trans_feasible[t]:
                        ax.text(t + i * 0.3, min_x - 0.1 * (max_x - min_x), str(next_scene))
                        i += 1
        else:
            reachset_vertices_u = defaultdict(list)
            reachset_vertices_l = defaultdict(list)
            for t in range(t0, tf + 1):
                for a in actor_ids:
                    reachset = reachsets[t][a]
                    reachset_vertices_u[a].append([dt * t, reachset.max_x])

            for t in range(tf, t0 - 1, -1):
                for a in actor_ids:
                    reachset = reachsets[t][a]
                    reachset_vertices_l[a].append([dt * t, reachset.min_x])

            for a, c in self.actor_colors.items():
                v_u = np.array(reachset_vertices_u[a])
                v_l = np.array(reachset_vertices_l[a])
                v_combined = np.vstack((v_u, v_l))
                ax.fill(v_combined[:, 1], v_combined[:, 0], c=c, fill=True, alpha=0.08)
                ax.plot(v_u[:, 1], v_u[:, 0], c=c, alpha=0.6, lw=0.4)
                ax.plot(v_l[:, 1], v_l[:, 0], c=c, alpha=0.6, lw=0.4)

        ax.set_xlabel('Position s [m]')
        ax.set_ylabel('Time t [s]')
        if xlim is not None:
            ax.set_xlim(xlim)
        return f

    def plot_reachset(self, t, reachset: ReachIntCC, ax, actor_id: int, show_reachsets=None, color=None):
        color = color if color is not None else self.actor_colors[actor_id]
        dt = self.con_sys.conf.dt
        if reachset.is_singular:
            try:
                ax.scatter(reachset.poly_reach.get_vertices()[0][0], t * dt,
                           marker="x", color=color,
                           zorder=20)
            except:
                df = 0
            # if show_reachsets == "template" and type(node) == LongitudinalNode:
            #     self.plot_reachsets_pos(t, t + 1, node.node_u.node_id, actor_ids=a, figure=ax,
            #                             plot_next_feasibility=False)
            if show_reachsets == "presample_reachset" and type(self) == LongitudinalNode:
                presample_reachset = self.reachsets_presampling[t][actor_id]
                ax.plot([presample_reachset.min_x, presample_reachset.max_x],
                        [dt * t, dt * t],
                        color=color, zorder=10, alpha=0.6)
        else:
            ax.plot([reachset.min_x, reachset.max_x],
                    [dt * t, dt * t],
                    color=color, zorder=10, alpha=0.2)

    @property
    def dx_plot(self):
        return {a: i_a / len(self.node_init.node_u.sampling_order) / 2.0 for i_a, a in
                enumerate(self.node_init.node_u.sampling_order)}

    @property
    def actor_colors(self):
        if self._actor_colors is None:
            colors = ["#dc2a2a", "#0051b6", "#1d8a0b", "#c4890b"]
            self._actor_colors = {a: colors[i_a] for i_a, a in enumerate(self.node_init.node_u.sampling_order)}
            # USING colormap
            # cmap = cm.get_cmap('brg')
            # n_a = len(self.node_init.node_u.sampling_order)
            # self._actor_colors = {a: cmap(i_a / n_a) for i_a, a in enumerate(self.node_init.node_u.sampling_order)}
        return self._actor_colors

    def __str__(self):
        return super(type(self), self).__str__() + f"(t {self.time_fixed}," \
                                                   f"input:~ {self.latest_input:.3f}, " \
                                                   f"current_actor: {self.current_actor}, " \
                                                   f"id: {self.node_id})"

    def prop_string(self, decimals: int):
        try:
            return str(f"i{{:.{decimals}f}}").format(self.latest_input, )
        except TypeError:
            return f"i{self.value}"

    def get_complete_trajectory(self) -> TrajData:
        traj_tmp = TrajData.combine_data(self.trajectories, self.lateral_trajectory,
                                         slots_2=self.lateral_trajectory.slot_type,
                                         with_ego2=False if self.time_fixed > 0 else True)
        traj_tmp.set_value(self.lateral_trajectory.get_value(traj_tmp.ego_id, 0, ST.lat_d),
                           actor_id=traj_tmp.ego_id, time=0, slot=ST.lat_d)
        return traj_tmp

    def get_cr_scenario(self, raise_error=True) -> Optional[Scenario]:
        if self.time_fixed < 0:
            if raise_error:
                raise ValueError
            else:
                return None

        traj_tmp = self.get_complete_trajectory()
        cosys = {a: self.con_sys.scenario_template.get_reference_path(actor_id=a,
                                                                      scene_sequence=self.node_init.node_u.sequence_node.scene_sequence)
                 for a in self.actor_colors}
        scenario = traj_tmp.convert_to_cr_scenario(
            self.con_sys.conf.length, self.con_sys.conf.width, ScenarioID(),
            self.con_sys.scenario_template.lane_section_network.lanelet_network,
            time_interval=Interval(0, self.time_fixed),
            cosys=cosys
        )
        return scenario


class ConcretizedNode(HierarchicalScenarioNode):
    """
    Node for representing lateral trajectories for longitudinal corridor defined by ConcretizedNode (node_u).
    """

    def find_children(self):
        return None

    def create_child_from_value(self, value):
        raise ValueError("Terminal Node doesn't have children")

    def find_random_child(self):
        return None

    @property
    def value(self):
        return 0

    hierarchy = 5

    @property
    def trajectories(self) -> TrajData:
        return self.node_u.trajectories

    @trajectories.setter
    def trajectories(self, _):
        raise NotImplementedError

    @property
    def is_terminal(self):
        return True

    def reward(self):
        return self.node_u.con_sys.conf.criticality_metric.evaluate(self.trajectories, self.node_u.con_sys.conf)

    def __init__(self,
                 node_u: LongitudinalNode,
                 nodes_l=None,
                 node_id: Optional[int] = None):
        super().__init__(node_u=node_u, nodes_l=nodes_l, node_id=node_id)

    @classmethod
    def init_from_longitudinal(cls, longitudinal_node: LongitudinalNode):
        node = cls(longitudinal_node)
        node.create_opt_traj()
        return node

    @property
    def node_u(self) -> LongitudinalNode:
        return self._node_u

    @node_u.setter
    def node_u(self, node_u):
        self.add_node_u(node_u)

    def simulate(self, mcts: MCTS, return_level=None) -> MCTSNode:
        logger.debug(f"leaf.simulate {self.__class__.__name__}")
        self.create_opt_traj()
        if mcts is not None:
            self.is_falsifying = self.node_u.con_sys.ego_monitor.check_failure(
                self.node_u.scene_id_trace[self.node_u.time_fixed],
                self.node_u.sequence_node.scene_sequence,
                node=self,
                raise_error=False)
            mcts.log.info(f"LongitudinalNode: node {self.node_id} actually compliant. t={self.node_u.time_fixed}, "
                          f"falsifying={self.is_falsifying}")

        # scenario = self.get_cr_scenario()
        # rnd = MPRenderer().create_video([scenario],
        #                                                        f"fail_t_{random.randint(0, 100000)}.mp4"),
        #                                 delta_time_steps=2,
        #                                 dt=100,
        #                                 draw_params={"axis_visible": False,
        #                                              "dynamic_obstacle": {"draw_icon": True, "show_label": True,
        #                                                                   "draw_shape": False}}
        #                                 )
        # self._backprogate_lateral_trajectory()
        # self._backprogate_lateral_trajectory()
        # import dill as pickle
        # with open(os.path.join(os.path.dirname(__file__), "../../test/planner_ressources/node_for_planner_testing.p"),
        #           "wb") as f:
        #     self.node_u.con_sys.scenario_template.lane_section_network = None
        #     self.node_u.con_sys.scenario_template._reference_paths = {}
        #     self.node_u.ego_planner._co = None
        #     self.node_u.con_sys.conf.ego_vehicle_planner._co = None
        #     pickle.dump(self, f)
        # raise ValueError
        return self

    def _create_lateral_constraints(self) -> Dict[int, Constraints]:
        """Requires longitudinal solution first."""
        con_sys = self.node_u.con_sys
        scene_sequence = self.node_u.sequence_node.scene_sequence
        lateral_constraints: Dict[int, Constraints] = {}
        width_half = con_sys.conf.width * 0.7
        for actor_id in con_sys.actors:
            traj_lon = self.node_u.trajectories.get_actor_view(actor_id, (ST.lon_s, ST.lon_v, ST.lon_a))
            d_target = []
            d_min = []
            d_max = []
            t_start = 0
            t_end = 0
            for scene_id in scene_sequence:
                t_end += self.node_u.node_init.node_u.node_u.scene_durations[scene_id]
                ref_path = con_sys.scenario_template. \
                    get_reference_path(actor_id, self.node_u.sequence_node.scene_sequence)
                target_lane_id = con_sys.scenario_template.get_target_lane(actor_id, scene_id)
                target_lane = con_sys.scenario_template.lane_section_network.get_lane(target_lane_id)
                # boundary_r, boundary_l = con_sys.scenario_template. \
                #     lane_section_network.sections[target_lane_id.section].boundaries
                left_lane, right_lane = con_sys.scenario_template.get_boundary_lane_ids(scene_id, actor_id)
                d_target.append(ref_path.compute_lateral_offset_of_lane(target_lane_id, traj_lon[t_start:t_end, 0],
                                                                        border_type="center"))
                d_bound_l = ref_path.compute_lateral_offset_of_lane(left_lane, traj_lon[t_start:t_end, 0],
                                                                    border_type="left")
                d_bound_r = ref_path.compute_lateral_offset_of_lane(right_lane, traj_lon[t_start:t_end, 0],
                                                                    border_type="right")
                lanes = con_sys.scenario_template.lane_mapping[scene_id][actor_id]
                if len(lanes) > 1:
                    init_lane_id = lanes[0]
                    init_lane = con_sys.scenario_template.lane_section_network.get_lane(init_lane_id)
                    d_init = ref_path.compute_lateral_offset_of_lane(init_lane_id, traj_lon[t_start:t_end, 0])
                    d_min.append(np.maximum(np.minimum(d_init - con_sys.conf.lane_width_half,
                                                       d_target[-1] - con_sys.conf.lane_width_half),
                                            d_bound_r + width_half)
                                 )
                    # upper bounds
                    d_max.append(np.minimum(np.maximum(d_init + con_sys.conf.lane_width_half,
                                                       d_target[-1] + con_sys.conf.lane_width_half),
                                            d_bound_l - width_half))
                else:
                    d_min.append(np.maximum(d_target[-1] - con_sys.conf.lane_width_half,
                                            d_bound_r + width_half))
                    d_max.append(np.minimum(d_target[-1] + con_sys.conf.lane_width_half,
                                            d_bound_l - width_half))

                t_start = t_end
            lateral_constraints[actor_id] = Constraints(np.concatenate(d_target), np.concatenate(d_min),
                                                        np.concatenate(d_max))

        return lateral_constraints

    def create_opt_traj(self):
        con_sys = self.node_u.con_sys
        lateral_constraints = self._create_lateral_constraints()
        for actor_id in con_sys.actors:
            if con_sys.conf.use_ego_planner and actor_id == con_sys.scenario_template.ego_actors:
                continue
            # print(actor_id)
            con_sys.conf.lateral_sampler.solve_with_trajdata(self.trajectories, actor_id,
                                                             constraints=lateral_constraints[actor_id],
                                                             params=con_sys.conf)

        self._backprogate_lateral_trajectory()

    def _backprogate_lateral_trajectory(self):
        # if self.node_u.con_sys.conf.use_ego_planner is False and self.node_u.lateral_trajectory is None:
        self.node_u.lateral_trajectory = TrajData.copy_from_slots(
            self.trajectories, TrajSlotType.CURVILINEAR_LAT_ACC, with_ego=True)
        # if self.node_u.lateral_trajectory is not None:
        #     self.node_u.lateral_trajectory.update_trajectory_with_traj_data(self.trajectories, (ST.lat_d, ST.lat_v),
        #                                                                     with_ego=False)
        #     print("REUSE trjadta!!", self.node_u.node_init.node_id)
        # else:
        #     # print("SET trjadta!!", self.node_u.node_init.node_id)
        #     self.node_u.lateral_trajectory =\
        #         TrajData.copy_from_slots(self.trajectories, TrajSlotType.CURVILINEAR_LAT, with_ego=False)

    def get_cr_scenario(self) -> Scenario:
        """:returns scenario in CommonRoad format"""
        conf = self.node_u.con_sys.conf
        st = self.node_u.con_sys.scenario_template
        cr_scenario = Scenario(dt=conf.dt, scenario_id=st.lane_section_network.map_id)
        cr_scenario.add_objects(st.lane_section_network.lanelet_network)
        for a, actor in st.actors.items():
            pos_curv = np.zeros([self.node_u.time_max + 1, 2])
            v_tmp = np.empty([self.node_u.time_max + 1])
            # a_tmp = np.zeros([self.time_max + 1])
            pos_curv[:, 1] = self.trajectories.get_actor_view(actor_id=a, slots=(ST.lat_d,)).flatten()
            for t, rs_tmp in self.node_u.reachsets.items():
                if rs_tmp[a].is_singular:
                    pos_curv[t, 0] = rs_tmp[a].min_x
                    v_tmp[t] = rs_tmp[a].min_y
                    # try:
                    #     a_tmp[t] = self.acceleration[t][a]
                    # except KeyError:
                    #     pp=0
                else:
                    pos_curv[t, 0] = rs_tmp[a].int_x
                    v_tmp[t] = (rs_tmp[a].int_y.start + rs_tmp[a].int_y.end) / 2

            pos_cart = st.get_reference_path(actor_id=a, scene_sequence=self.node_u.sequence_node.scene_sequence) \
                .convert_to_cart_coords(pos_curv)
            ori = compute_orientation_from_polyline(pos_cart)
            state_list = []
            for tt, pos in enumerate(pos_cart):
                state_list.append(State(
                    **{'position': pos, 'orientation': ori[tt],  # 'acceleration': a_tmp[tt],
                       'time_step': tt, 'velocity': v_tmp[tt]}))
            traj = Trajectory(initial_time_step=state_list[1].time_step, state_list=state_list[1:])

            assert a not in cr_scenario._id_set
            if actor.shape is None:
                shape = Rectangle(length=conf.length, width=conf.width)
            else:
                shape = actor.shape

            dyn_obs = DynamicObstacle(a, actor.actor_type, obstacle_shape=shape,
                                      initial_state=state_list[0], prediction=TrajectoryPrediction(traj, shape=shape))
            cr_scenario.add_objects(dyn_obs)

        return cr_scenario

    def prop_string(self, decimals: int):
        return "lat"

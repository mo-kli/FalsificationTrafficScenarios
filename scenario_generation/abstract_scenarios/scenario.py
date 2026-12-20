import json
import logging
import os.path
import sys
import warnings
from collections import defaultdict
from functools import lru_cache

import matplotlib.pyplot as plt

from scenario_generation.scenario_sampling.base_config import ScenarioSamplingParamsBase
from scenario_generation.abstract_scenarios.parser import parse_actors, parse_scenes, \
    parse_initial_intervals
from scenario_generation.abstract_scenarios.scene import Scene
from typing import Dict, List, Union, Set, Tuple, Optional
import networkx as nx
from cached_property import cached_property
from commonroad.common.file_reader import CommonRoadFileReader

from commonroad.common.util import Interval
from commonroad.scenario.lanelet import LaneletNetwork
from commonroad.scenario.scenario import Scenario, ScenarioID

from scenario_generation.base_config.scenario_parameters import ScenarioParamsBase
from scenario_generation.common.lanes import LaneSectionNetwork, LaneID, LaneSection, ReferencePath, SectionID
from scenario_generation.abstract_scenarios.actors import Actor, Vehicle
from scenario_generation.abstract_scenarios.predicates import OnLane, LaneRelation


class AbstractScenario:
    def __init__(self, lane_section_network: Union[LaneletNetwork, LaneSectionNetwork], map_id: ScenarioID,
                 conf: ScenarioParamsBase):
        self._scenes: Dict[int, Scene] = {}
        self._initial_scenes = set()
        self._scene_graph = nx.DiGraph()  # TODO: delete?
        self.conf: Union[ScenarioParamsBase, ScenarioSamplingParamsBase] = conf
        self.actors: Dict[int, Union[Actor, Vehicle]] = {}
        self._init_lane_section_network(lane_section_network, map_id)
        self.graph: Dict[int, nx.MultiDiGraph] = dict()  # TODO: delete?

        # maps actors to lanes  [scene_id][actor_id] = lane_id
        self._lane_mapping: Dict[int, Dict[int, List[LaneID]]] = defaultdict(dict)
        # stores in which direction lanes are changes (0: no change, 1: right to left, -1: left to right)
        self.lane_change_dir = defaultdict(dict)
        # maps actor_id and scene_id_sequence to reference path [actor id (scene_id,...)] = ReferencePath
        self._reference_paths = {}
        self._max_path_id = 0
        # maps section_id tuples to reference path ID
        self._sections2path_id = {}

    @classmethod
    def from_spec_file(cls, json_path: str,
                       overwrite_config: Optional[ScenarioSamplingParamsBase] = None) \
            -> Tuple["AbstractScenario", Dict[int, Interval], Dict[int, Interval]]:
        """
        Parses scenario specification from JSON file
        :param overwrite_config: optionally overwrite configuration from spec file.
        :param json_path: path to specification file
        :return:
        """
        with open(json_path, "r") as f:
            data = json.load(f)

        assert "type" in data and data["type"] == "scenario_specification"
        from importlib import import_module
        module = import_module(data["config_path"])
        conf = getattr(module, data["config_name"])() if overwrite_config is None else overwrite_config
        st = cls.from_map_file(map_file=data["map_file"], conf=conf)
        parse_actors(data["specification"]["actors"], st)
        if "scenes" in data["specification"]:
            parse_scenes(data["specification"]["scenes"], st)
        else:
            warnings.warn("no scenes provided!")

        return (st,) + parse_initial_intervals(data["specification"]["initial_intervals"], st)

    def _init_lane_section_network(self, lane_section_network, map_id):
        if type(lane_section_network) is LaneSectionNetwork:
            self.lane_section_network: LaneSectionNetwork = lane_section_network
        else:
            self.lane_section_network: LaneSectionNetwork = \
                LaneSectionNetwork.create_from_lanelet_network(lane_section_network, params=self.conf,
                                                               combine_lane_merges=True, map_id=map_id)

    @classmethod
    def from_map_file(cls, map_file: str, conf=ScenarioParamsBase()) -> "AbstractScenario":
        if not map_file.startswith("/"):
            path = os.path.join(os.path.dirname(__file__), "../../", map_file)
        else:
            path = map_file

        sc, _ = CommonRoadFileReader(path).open()
        return cls(sc.lanelet_network, map_id=sc.scenario_id, conf=conf)

    @cached_property
    def ego_actors(self) -> List[int]:
        return [a for a, actor in self.actors.items() if actor.is_ego]

    @cached_property
    def non_ego_actors(self) -> List[int]:
        return list(self.actors.keys() - self.ego_actors)

    @property
    def lane_mapping(self) -> Dict[int, Dict[int, List[LaneID]]]:
        """
        :return: mapping of actors to lanes (if changing lanes, also a list len > 1): [scene_id][actor_id] = lane_id
        """
        return self._lane_mapping

    @lane_mapping.setter
    def lane_mapping(self, _):
        raise NotImplementedError('Initialized automatically.')

    @classmethod
    def initialize(cls, scenes: Set[Scene],
                   lanelet_network: LaneletNetwork = None,
                   conf: ScenarioParamsBase = ScenarioParamsBase(),
                   map_id: Optional[ScenarioID] = None):
        sta = cls(lanelet_network, conf=conf, map_id=map_id)
        for s in scenes:
            sta.add_scene(s)

    def init_lane_mapping(self, scene_id: int):
        """Stores actor_ids from each lane"""
        rel = self.scenes[scene_id].relations
        for r in rel:
            if isinstance(r, LaneRelation):
                self._lane_mapping[scene_id][r.vehicle_id] = r.lanes
                if len(r.lanes) > 1 and r.lanes[0].is_adj(r.lanes[1]):
                    self.lane_change_dir[scene_id][r.vehicle_id] = 1 if r.lanes[0].lat < r.lanes[1].lat else -1
                else:
                    self.lane_change_dir[scene_id][r.vehicle_id] = 0

    def add_scene(self, scene: Scene):
        assert scene.scene_id not in self.scenes, f"Scene {scene} already exists!"
        self.scenes[scene.scene_id] = scene
        for n in scene.next_scenes:
            self._scene_graph.add_edge(scene.scene_id, n)

        for p in scene.prev_scenes:
            self._scene_graph.add_edge(p, scene.scene_id)

        if len(scene.prev_scenes) == 0:
            self.initial_scenes.add(scene.scene_id)

        self.init_lane_mapping(scene.scene_id)

    @property
    def initial_scenes(self) -> Set[int]:
        return self._initial_scenes

    @initial_scenes.setter
    def initial_scenes(self, _):
        raise NotImplementedError(f'Set automatically through {self.__class__}.add_scene().')

    @lru_cache()
    def is_final_scene(self, scene_id: int):
        return len(self.scenes[scene_id].next_scenes) == 0

    @property
    def scenes(self) -> Dict[int, Scene]:
        return self._scenes

    @scenes.setter
    def scenes(self, _):
        raise NotImplementedError(f'Add scenes through {self.__class__}.add_scene() only.')

    def get_all_scene_sequences(self) -> List[Tuple[int]]:
        """
        :returns: the set of all possible scene sequences
        """
        scene_seqs = []
        queue = [[s] for s in self.initial_scenes]
        while queue:
            path = queue.pop()
            if self.scenes[path[-1]].next_scenes:
                queue.extend([path + [s] for s in self.scenes[path[-1]].next_scenes])
            else:
                scene_seqs.append(tuple(path))

        return list(scene_seqs)

    def valid_scene_sequence(self, scene_sequence: Tuple[int, ...]) -> bool:
        """:returns whether given scene_sequence can be realized by template."""
        s_tmp = scene_sequence[0]
        if s_tmp not in self.initial_scenes:
            return False
        if len(scene_sequence) > 1:
            for s in scene_sequence[1:]:
                if s not in self.scenes[s_tmp].next_scenes:
                    return False
                s_tmp = s

        return True

    def add_actor(self, actors: Union[Actor, List[Actor]]):
        if not isinstance(actors, list):
            actors = [actors]

        for a in actors:
            if a.is_ego:
                # put ego actor in front
                self.actors = {a.id: a, **self.actors}
            else:
                self.actors[a.id] = a

    def make_path_id(self):
        max_path_id = self._max_path_id
        self._max_path_id += 1
        return max_path_id

    def get_target_lane(self, actor_id: int, scene_id: int) -> LaneID:
        """
        :return: ID of target lane of an actor
        """
        return self.lane_mapping[scene_id][actor_id][-1]

    def get_path_id(self, sections: Union[List[LaneSection], SectionID]):
        if type(sections) is LaneSection:
            sections = (s.sec_id for s in sections)

        if sections not in self._sections2path_id:
            self._sections2path_id[sections] = self.make_path_id()

        return self._sections2path_id[sections]

    def get_reference_path(self, actor_id: int, scene_sequence: Tuple[int, ...]) -> ReferencePath:
        """
        :returns: reference path for an actor defined in the scene_sequence.
        """
        key = (actor_id, scene_sequence)
        if (actor_id, scene_sequence) not in self._reference_paths:
            self._reference_paths[key] = self._create_reference_path(actor_id, scene_sequence)

        return self._reference_paths[key]

    def get_reference_path_if_unique(self, actor_id: int):
        """Method for retrieving reference paths if scene sequence is not known."""
        paths = [path for key, path in self._reference_paths.items() if actor_id == key[0]]
        if len(paths) == 1:
            return paths[0]
        else:
            keys = [key for key, path in self._reference_paths.items() if actor_id == key[0]]
            raise ValueError(f"More than one ref. path for {actor_id}: {keys}")

    def _create_reference_path(self, actor_id: int, scene_sequence: Tuple[int, ...]) -> ReferencePath:
        """:returns curvilinear coordinate system for lanelet path driven in the scene sequence IDs"""
        sections = []
        for s_id in scene_sequence:
            lane_id = self.lane_mapping[s_id][actor_id][0]
            if not sections or lane_id.section != sections[-1].sec_id:
                sections.append(self.lane_section_network.sections[lane_id.section])

        sections = tuple(sections)

        return ReferencePath(sections, self.get_path_id(scene_sequence))

    @lru_cache(128)
    def get_lane_bounds_lon(self, actor_id: int, lane_id: LaneID, scene_sequence: Tuple[int, ...],
                            add_tol_lb=False, add_tol_ub=False) \
            -> Tuple[float, float]:
        """
        :param add_tol_lb: add long. tolerance to lower lane bounds
        :param add_tol_ub: add long. tolerance to upper lane bounds
        :returns longitudinal lane bounds of lane_id in local coordinates of actor_id."""
        lane = self.lane_section_network.get_lane(lane_id)
        p: ReferencePath = self.get_reference_path(actor_id, scene_sequence)
        tol_lb = 0.0
        tol_ub = 0.0
        if add_tol_lb and self.lane_section_network.preceding_lanes(lane_id):
            tol_lb = self.conf.long_lane_overlap
        if add_tol_ub and self.lane_section_network.succeeding_lanes(lane_id):
            tol_ub = self.conf.long_lane_overlap

        return p.convert_to_curvilinear_coords(lane.lanelet.center_vertices[0])[0] - tol_lb, \
               p.convert_to_curvilinear_coords(lane.lanelet.center_vertices[-1])[0] + tol_ub

    @lru_cache(128)
    def get_lane_bounds_lat_at_lon(self, lon_pos: float, scene_id: int, actor_id: int,
                                   scene_sequence: Tuple[int, ...]) -> Tuple[float, float]:
        """

        :returns longitudinal lane bounds of lane_id in local coordinates of actor_id."""

        p: ReferencePath = self.get_reference_path(actor_id, scene_sequence)
        left_id, right_id = self.get_boundary_lane_ids(scene_id, actor_id)
        bounds = p.get_lateral_bound_at_s(lon_pos, right_id, border_type="right"), \
                 p.get_lateral_bound_at_s(lon_pos, left_id, border_type="left")
        logging.getLogger("scenario_generation.scenario_sampling").debug(f"lat bounds: {bounds}")
        return bounds

    def get_boundary_lane_ids(self, scene_id: int, actor_id: int) -> Tuple[LaneID, LaneID]:
        """
        Get ids of leftmost and rightmost lanes in a scene.
        :param scene_id:
        :param actor_id:
        :return:
        """
        lanes = self.lane_mapping[scene_id][actor_id]
        if self.lane_change_dir[scene_id][actor_id] >= 0:
            right = lanes[0]
            left = lanes[-1]
        else:
            left = lanes[0]
            right = lanes[-1]

        return left, right

    @lru_cache(1024)
    def get_reference_distance_lon(self, scene_sequence: Tuple[int, ...], scene_id: int, actor_0: int, actor_1: int):
        """:returns distance to couple coordinate systems with respect to reference point.
        See e.g. http://mediatum.ub.tum.de/doc/1545515/564242.pdf, Section II.B"""
        p0 = self.get_reference_path(actor_0, scene_sequence)
        p1 = self.get_reference_path(actor_1, scene_sequence)
        section0 = self.lane_mapping[scene_id][actor_0][0].section
        section1 = self.lane_mapping[scene_id][actor_1][0].section
        return p0.get_reference_distance_lon(p1, section0, section1)

    @classmethod
    def from_scenario(self, scenario: Scenario) -> 'AbstractScenario':
        """TODO: To be implemented. Generate high-level scenario representation from a concrete scenario."""
        raise NotImplementedError()

    @classmethod
    def merge(cls, *templates: 'AbstractScenario') -> 'AbstractScenario':
        paths = []
        for path in (path for template in templates for path in template.paths):
            if not next((p for p in paths if all(a == b for a, b in zip(p, path))), None):
                paths.append(path)

        new_template = AbstractScenario(templates[0].lane_section_network, paths=paths)
        scene_id = 0

        for actor in {actor for template in templates for actor in template.actors.values()}:
            new_template.add_actor(actor)

        for template in templates:
            for scene in template.scenes.values():
                scene.scene_id = scene_id
                scene_id += 1
                new_template.add_scene(scene)
        return new_template

    def create_graph(self):
        i = 0
        for scene_id, scene in self.scenes.items():
            graph = nx.MultiDiGraph()
            for r in scene.relations:
                for to_tmp in r.to:
                    graph.add_edge(r.from_, to_tmp, key=i, object=r)
                    i += 1

            self.graph[scene_id] = graph

    def __str__(self):
        actors = {v_id: str(v) for v_id, v in self.actors.items()}
        scenes = "\n\t".join([scene
                              for scene_id, scene in
                              sorted({scene_id: str(scene) for scene_id, scene in self.scenes.items()}.items())])
        return f"actors: {sorted(actors.items())}\n" \
               f"scenes: {scenes}\n" \
               f"lane_section_network: {self.lane_section_network}\n" \
               f"graph: {self.graph}"

    def __eq__(self, other):
        set_eq = lambda a, b: len(set(a) & set(b)) == len(list(a)) == len(list(b))
        return len(self.actors) == len(other.actors) \
               and set_eq(self.actors.values(), other.actors.values()) \
               and len(self.scenes) == len(other.scenes) \
               and set_eq(self.scenes.values(), other.scenes.values())

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash((*self.actors.keys(), *self.scenes.keys()))

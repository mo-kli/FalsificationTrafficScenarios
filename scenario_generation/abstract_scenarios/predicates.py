"""Implements relations between actors. Relation names should match those of
https://gitlab.lrz.de/maierhofer/commonroad_monitor/-/tree/master/crmonitor/predicates

Basic principles for relations:
1.  no redundancies: don't use predicates which are just the opposite of each other.
    E.g. only use isBehind and not IsInFrontOf as well.
2.  abstraction levels: Relation -> value_interval -> trajectory

"""
import enum
from abc import ABCMeta, abstractmethod
from enum import IntEnum
from typing import List, Union, Tuple, Set

import numpy as np
from commonroad.common.util import Interval
from scenario_generation.base_config.scenario_parameters import ScenarioParamsBase

from scenario_generation.common.lanes import LaneID

# allowed node types. int=actor_id, LaneID
from scenario_generation.scenario_sampling.reach_set import ReachIntCC
from scenario_generation.scenario_sampling.util import ConstraintTypeExt
from scenario_generation.abstract_scenarios.predicate_utils import get_safedist_halfspaces

NodeTypes = Union[int, LaneID]


class Origin(ReachIntCC):
    id = -1

    def __eq__(self, other):
        return type(other) == Origin and other.id == self.id

    def __hash__(self):
        return self.id

    @classmethod
    def initialize(cls) -> "Origin":
        return super().initialize(0.0, 0.0, 0.0, 0.0, scenario_params=ScenarioParamsBase())

    def __int__(self):
        return self.id

    def __str__(self):
        return "ORIGIN predicate"

ORIGIN = Origin.initialize()


class Relation(metaclass=ABCMeta):
    constraint_types: Set[ConstraintTypeExt] = set()

    def __init__(self,
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None):
        """
        Abstract class for relations x(t).
        :param duration_range: min/max time duration in which the exporession holds
        :param trajectory: concrete trajectory x(t)\in value_range of the relation. trajectory.size() in time_interval.
        :param scene_id:
        """
        self.duration_range = duration_range
        self._trajectory = trajectory
        self.scene_id = scene_id

    """Properties for graph representation"""

    @property
    @abstractmethod
    def from_(self) -> NodeTypes:
        """Start node of this relation."""
        pass

    @property
    @abstractmethod
    def to(self) -> List[NodeTypes]:
        """End node(s) of this relation."""
        pass

    def __str__(self):
        string = type(self).__name__
        if hasattr(self, 'value_range'):
            string += f": [{self.value_range.start},{self.value_range.end}]"
        return string

    def __eq__(self, other):
        return str(self) == str(other)

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(str(self))


class LaneRelation(Relation, metaclass=ABCMeta):
    constraint_types = {ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION,
                        ConstraintTypeExt.LATERAL_CURVILINEAR_POSITION}

    def __init__(self,
                 vehicle_id: int,
                 lanes: List[LaneID],
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None):
        """
        Abstract class for real-valued relations x(t).
        :param lanes: initial values of x(t)
        :param duration_range: min/max time duration in which the exporession holds
        :param trajectory: concrete sequence x(t) of lanes the vehicle drives on.
        :param scene_id:
        """
        self.lanes = lanes
        assert isinstance(vehicle_id, int)
        self.vehicle_id = vehicle_id
        super().__init__(duration_range, trajectory, scene_id)

    @property
    def from_(self):
        return self.vehicle_id

    @property
    def to(self):
        return self.lanes


class OnLane(LaneRelation):
    def __init__(self,
                 vehicle_id: int,
                 lane: LaneID,
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None,
                 s_range: Tuple[float, float] = None):
        """
        Defines a vehicle with vehicle_id to be on lane at scene_id
        :param vehicle_id: vehicle part of this relation
        :param lane: lane the vehicle has to be on
        :param duration_range:
        :param trajectory:
        :param scene_id:
        :param s_range: Range of allowed s values for this vehicle wrt. to the Curvilinear length of it's lane
        """
        self.vehicle_id = vehicle_id
        self.lane = lane
        self.s_range: Tuple[float, float] = s_range if s_range else tuple()
        super().__init__(vehicle_id, [lane], duration_range, trajectory,
                         scene_id)

    def update_s_range(self, new_range: Tuple[float, float]):
        assert len(new_range) == 2
        if not self.s_range:
            self.s_range = new_range
        else:
            self.s_range = (max(self.s_range[0], new_range[0]), min(self.s_range[1], new_range[1]))

    def __eq__(self, other: 'OnLane'):
        return type(self) == type(other) \
               and self.vehicle_id == other.vehicle_id \
               and self.lane == other.lane \
               and len(self.lanes) == len(other.lanes) \
               and all(a == b for a, b in zip(self.lanes, other.lanes)) \
               and len(self.s_range) == len(other.s_range) \
               and all(np.isclose(a, b) for a, b in zip(self.s_range, other.s_range))

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash((self.vehicle_id, self.lane, *self.lanes, *self.s_range))

    def __str__(self) -> str:
        """defines variable for self.vehicle_id to be on lane self.lane

        Returns:
            str: LTL description
        """
        r = f"_{self.s_range[0]:.2f}_{self.s_range[1]:.2f}" if self.s_range else ""
        return f"{self.vehicle_id}on{self.lane}{r}"

    def retrieve_lon_constraints(self, cs: "ConstraintSystem", scene_id: int) -> None:
        add_tol_lb = True if scene_id != cs.scene_sequence[0] else False
        add_tol_ub = True if not cs.scenario_template.is_final_scene(scene_id) else False
        lb, ub = cs.scenario_template.get_lane_bounds_lon(self.vehicle_id, self.lane, cs.scene_sequence,
                                                          add_tol_lb=add_tol_lb,
                                                          add_tol_ub=add_tol_ub)
        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION] \
            .add_edge(ORIGIN,
                      self.vehicle_id,
                      lb=lb,
                      ub=ub,
                      func_type=ConstraintFuncType.CONST,
                      mirror=True,
                      object=self)

    def retrieve_lon_constraints_new(self, cs: "ConstraintSystem", scene_id: int) -> None:
        add_tol_lb = True if scene_id != cs.scene_sequence[0] else False
        add_tol_ub = True if not cs.scenario_template.is_final_scene(scene_id) else False
        lb, ub = cs.scenario_template.get_lane_bounds_lon(self.vehicle_id, self.lane, cs.scene_sequence,
                                                          add_tol_lb=add_tol_lb,
                                                          add_tol_ub=add_tol_ub)
        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION] \
            .add_edge(ORIGIN,
                      self.vehicle_id,
                      ub=ub,
                      func_type=ConstraintFuncType.CONST,
                      mirror=False,
                      object=self)
        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION] \
            .add_edge(self.vehicle_id,
                      ORIGIN,
                      ub=-lb,
                      func_type=ConstraintFuncType.CONST,
                      mirror=False,
                      object=self)

    def retrieve_lat_constraints(self, cs: "ConstraintSystem", scene_id: int) -> None:
        lb, ub = cs.scenario_template.get_lane_bounds_lat(self.vehicle_id, self.lane, cs.scene_sequence)

        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION] \
            .add_edge(ORIGIN,
                      self.vehicle_id,
                      lb=lb,
                      ub=ub,
                      func_type=ConstraintFuncType.CONST,
                      object=self)


class OnCritical(OnLane):
    def __init__(self,
                 vehicle_id: int,
                 lane: LaneID,
                 lanes: Set[LaneID],
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None,
                 s_range: Tuple[float, float] = None):
        """
        Defines a critical section, only a single vehicle can enter at a time.
        :param vehicle_id: v_id
        :param lane: lane the critical section lies on. Ex.:
        4.1_pre -> oncritical 4.1 -> 4.1_post
        :param lanes: all lanes which are part of the intersection
        :param duration_range:
        :param trajectory:
        :param scene_id: scene_id for this relation
        :param s_range: Range of allowed s values for this vehicle wrt. to the Curvilinear length of it's lane
        """
        super().__init__(vehicle_id, lane=lane, duration_range=duration_range, trajectory=trajectory, scene_id=scene_id,
                         s_range=s_range)
        self.lanes = lanes

    def __str__(self):
        """
        Defines a variable for vehicle_id to be on the critical section on lane, with lanes
        :return:
        """
        r = f"_{self.s_range[0]:.2f}_{self.s_range[1]:.2f}" if self.s_range else ""
        return f"{self.vehicle_id}oncritical_{str(self.lane)}{r}_{'_'.join([str(l) for l in sorted(self.lanes)])}"


class ChangingLanes(LaneRelation):
    def __init__(self,
                 vehicle_id: int,
                 lanes: List[LaneID],
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None):
        assert len(lanes) == 2
        super().__init__(vehicle_id, lanes, duration_range, trajectory,
                         scene_id)

    def __str__(self) -> str:
        """eventually be on each of the lanes specified in self.lanes

        Returns:
            str: LTL description
        """

        def go_to_lane(lanes):
            on_lane = OnLane(self.vehicle_id, lanes[0], self.duration_range,
                             self._trajectory, self.scene_id)
            on_next_lane = f"& {go_to_lane(lanes[1:])}" if len(
                lanes[1:]) > 0 else ""
            return f"F({str(on_lane)}{on_next_lane})"

        return go_to_lane(self.lanes)

    def retrieve_lon_constraints_new(self, cs: "ConstraintSystem", scene_id: int) -> None:
        add_tol_lb = True if scene_id != cs.scene_sequence[0] else False
        add_tol_ub = True if not cs.scenario_template.is_final_scene(scene_id) else False
        lb = -np.inf
        ub = np.inf
        for lane in self.lanes:
            lb_tmp, ub_tmp = cs.scenario_template.get_lane_bounds_lon(self.vehicle_id, lane, cs.scene_sequence,
                                                              add_tol_lb=add_tol_lb,
                                                              add_tol_ub=add_tol_ub)
            lb = max(lb, lb_tmp)
            ub = min(ub, ub_tmp)

        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION] \
            .add_edge(ORIGIN,
                      self.vehicle_id,
                      ub=ub,
                      func_type=ConstraintFuncType.CONST,
                      mirror=False,
                      object=self)
        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION] \
            .add_edge(self.vehicle_id,
                      ORIGIN,
                      ub=-lb,
                      func_type=ConstraintFuncType.CONST,
                      mirror=False,
                      object=self)


class RelationContinuous(Relation, metaclass=ABCMeta):
    def __init__(self,
                 value_range: Interval,
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None):
        """
        Abstract class for real-valued relations x(t).
        :param value_range: min/max values of x(t)
        :param duration_range: min/max time duration in which the expression holds
        :param trajectory: concrete trajectory x(t)\in value_range of the relation. trajectory.size() \in time_interval
        :param scene_id:
        """
        self._value_range = None
        self.value_range = value_range
        super().__init__(duration_range, trajectory, scene_id)

    @property
    def trajectory(self):
        return self._trajectory

    @trajectory.setter
    def trajectory(self, trajectory: np.ndarray):
        assert self.duration_range.contains(trajectory.size)
        self._trajectory = trajectory

    @abstractmethod
    def retrieve_lon_constraints(self, cs: "ConstraintSystem", scene_id: int) -> None:
        pass


class LongitudinalPositionBounds(RelationContinuous):
    def __init__(self,
                 vehicle_0: int,
                 value_range: Interval,
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None):
        super().__init__(value_range, duration_range, trajectory, scene_id)
        self.vehicle_0 = vehicle_0

    @property
    def from_(self) -> NodeTypes:
        return ORIGIN

    @property
    def to(self) -> List[NodeTypes]:
        return [self.vehicle_0]

    def retrieve_lon_constraints(self, cs: "ConstraintSystem", scene_id: int) -> None:
        # cs.add_linear_position_constraint([self.vehicle_0, self.vehicle_1],
        #                                   np.array([-1.0, 1.0]),
        #                                   self.value_range.start - ds,
        #                                   self.value_range.end - ds)

        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION] \
            .add_edge(ORIGIN,
                      self.vehicle_0,
                      lb=self.value_range.start,
                      ub=self.value_range.end,
                      func_type=ConstraintFuncType.CONST,
                      mirror=True,
                      object=self)

    def retrieve_lon_constraints_new(self, cs: "ConstraintSystem", scene_id: int) -> None:
        # cs.add_linear_position_constraint([self.vehicle_0, self.vehicle_1],
        #                                   np.array([-1.0, 1.0]),
        #                                   self.value_range.start - ds,
        #                                   self.value_range.end - ds)

        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION] \
            .add_edge(ORIGIN,
                      self.vehicle_0,
                      ub=self.value_range.end,
                      func_type=ConstraintFuncType.CONST,
                      mirror=False,
                      object=self)

        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION] \
            .add_edge(self.vehicle_0,
                      ORIGIN,
                      ub=-self.value_range.start,
                      func_type=ConstraintFuncType.CONST,
                      mirror=False,
                      object=self)

class LongitudinalVelocityBounds(RelationContinuous):
    def __init__(self,
                 vehicles: List[int],
                 value_range: Interval,
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None):
        super().__init__(value_range, duration_range, trajectory, scene_id)
        assert all(isinstance(v, int) for v in vehicles)
        self.vehicles = vehicles

    @property
    def from_(self) -> NodeTypes:
        return ORIGIN

    @property
    def to(self) -> List[NodeTypes]:
        return self.vehicles

    def retrieve_lon_constraints(self, cs: "ConstraintSystem", scene_id: int) -> None:
        # cs.add_linear_position_constraint([self.vehicle_0, self.vehicle_1],
        #                                   np.array([-1.0, 1.0]),
        #                                   self.value_range.start - ds,
        #                                   self.value_range.end - ds)
        for v in self.vehicles:
            cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY] \
                .add_edge(ORIGIN,
                          v,
                          lb=self.value_range.start,
                          ub=self.value_range.end,
                          func_type=ConstraintFuncType.CONST,
                          mirror=True,
                          object=self)

    def retrieve_lon_constraints_new(self, cs: "ConstraintSystem", scene_id: int) -> None:
        # cs.add_linear_position_constraint([self.vehicle_0, self.vehicle_1],
        #                                   np.array([-1.0, 1.0]),
        #                                   self.value_range.start - ds,
        #                                   self.value_range.end - ds)
        for v in self.vehicles:
            cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY] \
                .add_edge(ORIGIN,
                          v,
                          ub=self.value_range.end,
                          func_type=ConstraintFuncType.CONST,
                          mirror=False,
                          object=self)
            cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY] \
                .add_edge(v,
                          ORIGIN,
                          ub=-self.value_range.start,
                          func_type=ConstraintFuncType.CONST,
                          mirror=False,
                          object=self)


class RelationInteger(Relation, metaclass=ABCMeta):
    def __init__(self,
                 value_range: Interval,
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None):
        """
        Abstract class for integer-valued relations x(t).
        :param value_range: min/max values of x(t)
        :param duration_range: min/max time duration in which the expression holds
        :param trajectory: concrete trajectory x(t)\in value_range of the relation. trajectory.size() \in time_interval
        :param scene_id:
        """
        self._value_range = None
        self.value_range = value_range
        super().__init__(duration_range, trajectory, scene_id)

    @property
    def trajectory(self):
        return self._trajectory

    @trajectory.setter
    def trajectory(self, trajectory: np.ndarray):
        assert self.duration_range.contains(trajectory.size)
        self._trajectory = trajectory


#
# class RelationBinary(Relation, metaclass=ABCMeta):
#     def __init__(self,
#                  vehicle_0: int,
#                  vehicle_1: int,
#                  duration_range: Interval = None,
#                  trajectory: np.ndarray = None,
#                  scene_id: int = None):
#         """
#         Abstract class for Relations involving two vehicles
#         :param vehicle_0:
#         :param vehicle_1:
#         :param duration_range:
#         :param trajectory:
#         :param scene_id:
#         """
#         self.vehicle_0 = vehicle_0
#         self.vehicle_1 = vehicle_1
#         super().__init__(duration_range, trajectory, scene_id)


class IsBehind(RelationContinuous):
    constraint_types = ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION

    def __init__(self,
                 value_range: Interval,
                 vehicle_0: int,
                 vehicle_1: int,
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None):
        """
        actor_0 is behind actor_1 with distance d = s_1 - s_0 > 0
        :param value_range:
        :param vehicle_0: rear vehicle
        :param vehicle_1: front vehicle
        :param duration_range:
        :param trajectory: concrete distance d(t) = s_1 - s_0
        :param scene_id:
        """
        assert isinstance(vehicle_0, int)
        assert isinstance(vehicle_1, int)
        self.vehicle_0 = vehicle_0
        self.vehicle_1 = vehicle_1
        super().__init__(value_range, duration_range, trajectory, scene_id)

    @property
    def value_range(self):
        return self._value_range

    @value_range.setter
    def value_range(self, value_range):
        self._value_range = value_range

    @property
    def from_(self) -> NodeTypes:
        return self.vehicle_0

    @property
    def to(self) -> List[NodeTypes]:
        return [self.vehicle_1]

    def retrieve_lon_constraints(self, cs: "ConstraintSystem", scene_id: int) -> None:
        ds = cs.get_reference_distance_lon(self.vehicle_0, self.vehicle_1, scene_id)
        # cs.add_linear_position_constraint([self.vehicle_0, self.vehicle_1],
        #                                   np.array([-1.0, 1.0]),
        #                                   self.value_range.start - ds,
        #                                   self.value_range.end - ds)

        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION] \
            .add_edge(self.vehicle_0,
                      self.vehicle_1,
                      lb=self.value_range.start - ds,
                      ub=self.value_range.end - ds,
                      func_type=ConstraintFuncType.LINEAR,
                      mirror=True,
                      object=self)

    def retrieve_lon_constraints_new(self, cs: "ConstraintSystem", scene_id: int) -> None:
        ds = cs.get_reference_distance_lon(self.vehicle_0, self.vehicle_1, scene_id)
        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION] \
            .add_edge(self.vehicle_0,
                      self.vehicle_1,
                      ub=self.value_range.end - ds,
                      func_type=ConstraintFuncType.LINEAR,
                      mirror=False,
                      object=self)
        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION] \
            .add_edge(self.vehicle_1,
                      self.vehicle_0,
                      ub=-(self.value_range.start - ds),
                      func_type=ConstraintFuncType.LINEAR,
                      mirror=False,
                      object=self)

    def __str__(self) -> str:
        return f"{self.vehicle_0}behind{self.vehicle_1}"


class KeepsSafeDistance(IsBehind):
    def __init__(self,
                 vehicle_0: int,
                 vehicle_1: int,
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None):
        """
        actor_0 is behind actor_1 with distance d = s_1 - s_0 > 0
        :param value_range:
        :param vehicle_0: rear vehicle
        :param vehicle_1: front vehicle
        :param duration_range:,
        :param trajectory: concrete distance d(t) = s_1 - s_0
        :param scene_id:
        """
        super().__init__(None, vehicle_0, vehicle_1, duration_range, trajectory, scene_id)

    def retrieve_lon_constraints(self, cs: "ConstraintSystem", scene_id: int) -> None:
        ds = cs.get_reference_distance_lon(self.vehicle_0, self.vehicle_1, scene_id)

        # cs.add_linear_position_constraint([self.vehicle_0, self.vehicle_1],
        #                                   np.array([-1.0, 1.0]),
        #                                   self.value_range.start - ds,
        #                                   self.value_range.end - ds)

        def constrain_safe_dist(reach_0: ReachIntCC, reach_1: ReachIntCC,
                                t_react=cs.conf.t_react, a_min_f=cs.conf.a_min, a_min_l=cs.conf.a_min):
            get_safedist_halfspaces(reach_0.poly_reach, reach_1.poly_reach, t_react, a_min_f=a_min_f, a_min_l=a_min_l,
                                    delta_cosy=ds)

        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_POSITION] \
            .add_edge(self.vehicle_0,
                      self.vehicle_1,
                      lb=None,
                      ub=None,
                      func=constrain_safe_dist,
                      func_type=ConstraintFuncType.NONLINEAR,
                      object=self)


class LateralDistanceLeft(RelationContinuous):
    def __init__(self,
                 value_range: Interval,
                 vehicle_0: int,
                 vehicle_1: int,
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None):
        """
        lateral distance dd = d_actor_1 - d_actor_0
        :param value_range:
        :param vehicle_0: source vehicle
        :param vehicle_1: target vehicle
        :param duration_range:
        :param trajectory: concrete distance d(t) = s_1 - s_0
        :param scene_id:
        """
        self.vehicle_0 = vehicle_0
        self.vehicle_1 = vehicle_1
        super().__init__(value_range, duration_range, trajectory, scene_id)

    @property
    def value_range(self):
        return self._value_range

    @value_range.setter
    def value_range(self, value_range):
        assert value_range.start >= 0.0
        self._value_range = value_range

    @property
    def from_(self) -> NodeTypes:
        return self.vehicle_0

    @property
    def to(self) -> List[NodeTypes]:
        return [self.vehicle_1]


class DrivesFaster(RelationContinuous):
    def __init__(self,
                 value_range: Interval,
                 vehicle_0: int,
                 vehicle_1: int,
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None):
        """
        actor_1 is faster than actor_0 with distance dv = v_1 - v_0 > 0
        :param value_range:
        :param vehicle_0: rear vehicle
        :param vehicle_1: front vehicle
        :param duration_range:
        :param trajectory: concrete distance d(t) = s_1 - s_0
        :param scene_id:
        """
        assert isinstance(vehicle_0, int)
        assert isinstance(vehicle_1, int)
        self.vehicle_0 = vehicle_0
        self.vehicle_1 = vehicle_1
        super().__init__(value_range, duration_range, trajectory, scene_id)

    @property
    def value_range(self):
        return self._value_range

    @value_range.setter
    def value_range(self, value_range):
        self._value_range = value_range

    @property
    def from_(self) -> NodeTypes:
        return self.vehicle_0

    @property
    def to(self) -> List[NodeTypes]:
        return [self.vehicle_1]

    def retrieve_lon_constraints(self, cs: "ConstraintSystem", scene_id: int) -> None:
        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY] \
            .add_edge(self.vehicle_0,
                      self.vehicle_1,
                      lb=self.value_range.start,
                      ub=self.value_range.end,
                      func_type=ConstraintFuncType.LINEAR,
                      mirror=False,
                      object=self)

    def retrieve_lon_constraints_new(self, cs: "ConstraintSystem", scene_id: int) -> None:
        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY] \
            .add_edge(self.vehicle_0,
                      self.vehicle_1,
                      ub=self.value_range.end,
                      func_type=ConstraintFuncType.LINEAR,
                      mirror=False,
                      object=self)
        cs.constraint_graphs[scene_id][ConstraintTypeExt.LONGITUDINAL_CURVILINEAR_VELOCITY] \
            .add_edge(self.vehicle_1,
                      self.vehicle_0,
                      ub=-self.value_range.start,
                      func_type=ConstraintFuncType.LINEAR,
                      mirror=False,
                      object=self)

    def __str__(self) -> str:
        return f"{self.vehicle_0}faster{self.vehicle_1}"


# High Level predicates

class OnSameLane(RelationInteger):
    def __init__(self,
                 value_range: Interval,
                 vehicle_0: int,
                 vehicle_1: int,
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None):
        """
        actor_1 is on the same lane as actor_0 with distance dv = v_1 - v_0 > 0
        :param value_range:
        :param vehicle_0: vehicle a
        :param vehicle_1: vehicle b
        :param duration_range:
        :param trajectory: concrete distance d(t) = s_1 - s_0
        :param scene_id:
        """
        assert isinstance(vehicle_0, int)
        assert isinstance(vehicle_1, int)
        self.vehicle_0 = vehicle_0
        self.vehicle_1 = vehicle_1
        super().__init__(value_range, duration_range, trajectory, scene_id)

    @property
    def from_(self) -> NodeTypes:
        return self.vehicle_0

    @property
    def to(self) -> List[NodeTypes]:
        return [self.vehicle_1]

    def __str__(self) -> str:
        return f"{self.vehicle_0}samelane{self.vehicle_1}"


class ChangeToCommonLane(RelationInteger):
    def __init__(self,
                 value_range: Interval,
                 vehicle_0: int,
                 vehicle_1: int,
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None):
        """
        actor_1 is on the same lane as actor_0 with distance dv = v_1 - v_0 > 0
        :param value_range:
        :param vehicle_0: vehicle a
        :param vehicle_1: vehicle b
        :param duration_range:
        :param trajectory: concrete distance d(t) = s_1 - s_0
        :param scene_id:
        """
        self.vehicle_0 = vehicle_0
        self.vehicle_1 = vehicle_1
        super().__init__(value_range, duration_range, trajectory, scene_id)

    @property
    def from_(self) -> NodeTypes:
        return self.vehicle_0

    @property
    def to(self) -> List[NodeTypes]:
        return [self.vehicle_1]

    def __str__(self) -> str:
        # !0samelane1
        # 0samelane1 & (0behind1 | 1behind0)
        return ""


class Overtakes(RelationInteger):
    def __init__(self,
                 value_range: Interval,
                 vehicle_0: int,
                 vehicle_1: int,
                 duration_range: Interval = None,
                 trajectory: np.ndarray = None,
                 scene_id: int = None):
        """
        actor_1 is on the same lane as actor_0 with distance dv = v_1 - v_0 > 0
        :param value_range:
        :param vehicle_0: vehicle a
        :param vehicle_1: vehicle b
        :param duration_range:
        :param trajectory: concrete distance d(t) = s_1 - s_0
        :param scene_id:
        """
        self.vehicle_0 = vehicle_0
        self.vehicle_1 = vehicle_1
        super().__init__(value_range, duration_range, trajectory, scene_id)

    @property
    def from_(self) -> NodeTypes:
        return self.vehicle_0

    @property
    def to(self) -> List[NodeTypes]:
        return [self.vehicle_1]

    def __str__(self) -> str:
        # 0samelane1 & 0behind1
        # !0samelane1 & !0behind1
        # 0samelane1 & 1behind0
        return f"{self.vehicle_0}overtakes{self.vehicle_1}"


class ConstraintFuncType(IntEnum):
    CONST = 0
    LINEAR = 1
    QUAD = 2
    NONLINEAR = 3

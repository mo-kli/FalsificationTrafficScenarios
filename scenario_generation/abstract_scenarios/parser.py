import warnings
from typing import List, Union, Dict, Tuple

from commonroad.common.util import Interval
from scenario_generation.common.lanes import LaneID, LaneSectionNetwork
from scenario_generation.abstract_scenarios.actors import Actor, Vehicle
from scenario_generation.abstract_scenarios.predicates import IsBehind, OnLane, LongitudinalVelocityBounds, Relation, \
    ChangingLanes, DrivesFaster
from scenario_generation.abstract_scenarios.scene import Scene


def interval_from_list(arglist: list, val_type=float):
    assert len(arglist) == 2
    try:
        return Interval(val_type(arglist[0]), val_type(arglist[1]))
    except AssertionError as e:
        warnings.warn(f"Invalid interval: {arglist}!")
        raise ValueError from e


def lane_id_from_list(arglist: list, lane_section_network:LaneSectionNetwork) -> List[LaneID]:
    if type(arglist[0]) == list:
        lane_ids = []
        for args in arglist:
            assert len(args) == 2
            lane_ids.append(LaneID(lane_section_network.get_section_id(int(args[0])), int(args[1])))
        return lane_ids
    else:
        assert len(arglist) == 2
        return [LaneID(lane_section_network.get_section_id(int(arglist[0])), int(arglist[1]))]


def actor_id_from_str(id_str, st: "AbstractScenario"):
    id0 = int(id_str)
    assert id0 in st.actors, f"Did not find actor id {id0} in actor list!"
    return id0


def parse_actors(actor_data: List[Dict[str, Union[int,str]]], st: "AbstractScenario"):
    def check_is_ego(data):
        return "ego_actor" in data and data["ego_actor"] is True

    for actor in actor_data:
        actor_type = actor["type"]
        if actor_type == "vehicle":
            planner_kwargs = None
            if check_is_ego(actor):
                if "planner_kwargs" in actor:
                    planner_kwargs = actor["planner_kwargs"]
                is_ego = True
            else:
                is_ego = False

            st.add_actor(Vehicle.init_constraint_mode(id=actor["id"], conf=st.conf, is_ego=is_ego,
                                                      planner_kwargs=planner_kwargs)
                         )
        else:
            raise NotImplementedError(f"parsing {type} not implemented!")


def parse_scenes(data, st: "AbstractScenario"):
    for scene_data in data:
        relations = parse_predicates(scene_data["predicates"], st)
        # try:
        #     failure_conditions = parse_predicates(scene_data["failure_conditions"], st)
        # except KeyError:
        #     failure_conditions = None
        duration = interval_from_list(scene_data["duration"])
        st.add_scene(Scene(
            scene_id=scene_data["id"],
            relations=relations,
            # failure_conditions=failure_conditions,
            duration_range=duration,
            prev_scenes=scene_data["predecessors"],
            next_scenes=scene_data["successors"],
            description=scene_data["description"] if "description" in scene_data else None,
        ))


def parse_predicates(predicate_data: List[dict], st: "AbstractScenario") -> List[Relation]:
    """
    Parse predicates from dictionary
    :param predicate_data: list of predicates parsed from JSON file
    :param lane_section_network: for checking existance of lane_ids
    :return: list of predicate objects
    """
    predicates = []
    for predicate in predicate_data:
        predicate_type = predicate["type"]
        try:
            if predicate_type == "IsBehind":
                id0 = actor_id_from_str(predicate["id0"], st)
                id1 = actor_id_from_str(predicate["id1"], st)
                predicates.append(IsBehind(interval_from_list(predicate["value"]), id0, id1))
            elif predicate_type == "InLanelets":
                for id0, lane_ids in predicate["value"].items():
                    id0 = actor_id_from_str(id0, st)
                    lane_ids = lane_id_from_list(lane_ids, st.lane_section_network)
                    assert all(st.lane_section_network.has_lane_id(lane_id) for lane_id in lane_ids)
                    if len(lane_ids) == 1:
                        predicates.append(OnLane(int(id0), lane_ids[0]))
                    else:
                        predicates.append(ChangingLanes(int(id0), lane_ids))
            elif predicate_type == "DrivesFaster":
                id0 = actor_id_from_str(predicate["id0"], st)
                id1 = actor_id_from_str(predicate["id1"], st)
                predicates.append(DrivesFaster(interval_from_list(predicate["value"]), id0, id1))
            elif predicate_type == "LongitudinalVelocityBounds":
                predicates.append(LongitudinalVelocityBounds(predicate["id0"], value_range=interval_from_list(predicate["value"])))
            else:
                ValueError(f"unknown predicate {predicate_type}")
        except BaseException as e:
            raise ValueError(f"Error when parsing predicate {predicate}")

    return predicates


def parse_initial_intervals(data, st: "AbstractScenario") -> Tuple[Dict[int,Interval], Dict[int,Interval]]:
    position_interval = {}
    velocity_interval = {}
    for act_id, values in data.items():
        position_interval[actor_id_from_str(act_id, st)] = interval_from_list(values["lon_position"])
        velocity_interval[actor_id_from_str(act_id, st)] = interval_from_list(values["lon_velocity"])

    assert set(st.actors.keys()) == set(position_interval.keys())
    assert set(st.actors.keys()) == set(velocity_interval.keys())
    return position_interval, velocity_interval

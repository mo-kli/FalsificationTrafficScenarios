from abc import abstractmethod, ABCMeta
from typing import Dict, List, Optional, Any

from commonroad.geometry.shape import Shape, Rectangle
from commonroad.scenario.obstacle import ObstacleType
from scenario_generation.base_config.scenario_parameters import ScenarioParamsBase
from scenario_generation.scenario_sampling.constraints import Variable


class StateLongitudinal:
    """
    Longitudinal state in curvilinear coordinate system
    """
    __slots__ = ['s', 'v', 'a', 'j']

    def __init__(self, **kwargs):
        """ Elements of state vector are determined during runtime."""
        for (field, value) in kwargs.items():
            setattr(self, field, value)

    @property
    def attributes(self) -> List[str]:
        """ Returns all dynamically set attributes of an instance of State.

        :return: subset of slots which are dynamically assigned to the object.
        """
        attributes = list()
        for slot in self.__slots__:
            if hasattr(self, slot):
                attributes.append(slot)
        return attributes

    def __str__(self):
        state = '\n'
        for attr in self.attributes:
            state += attr
            state += '= {}\n'.format(self.__getattribute__(attr))
        return state


class StateLateral:
    """
    Lateral state in curvilinear coordinate system
    """
    __slots__ = ['d', 'theta', 'kappa', 'kappa_dot']

    def __init__(self, **kwargs):
        """ Elements of state vector are determined during runtime."""
        for (field, value) in kwargs.items():
            setattr(self, field, value)

    @property
    def attributes(self) -> List[str]:
        """ Returns all dynamically set attributes of an instance of State.

        :return: subset of slots which are dynamically assigned to the object.
        """
        attributes = list()
        for slot in self.__slots__:
            if hasattr(self, slot):
                attributes.append(slot)
        return attributes

    def __str__(self):
        state = '\n'
        for attr in self.attributes:
            state += attr
            state += '= {}\n'.format(self.__getattribute__(attr))
        return state


class CurvState:
    def __init__(self, long: StateLongitudinal, lat: StateLateral):
        self.long: StateLongitudinal = long
        self.lat: StateLateral = lat


class Actor(metaclass=ABCMeta):
    _id_set = set()

    def generate_id(self):
        new_id = max(Actor._id_set) + 1
        Actor._id_set.add(new_id)
        return new_id

    @abstractmethod
    def __init__(self, id: int, actor_type: ObstacleType, shape: Shape = None, is_ego: bool = False,
                 planner_kwargs: Optional[Dict[str, Any]]=None):
        self._id = None
        self.id = id
        self.actor_type: ObstacleType = actor_type
        self.shape = shape
        self.is_ego: bool = is_ego
        assert not ((not is_ego) and planner_kwargs is not None), f"planner_kwargs only permitted for ego actors!"
        self.planner_kwargs: Dict[str, Any] = planner_kwargs or {}

    @property
    def id(self):
        return self._id

    @id.setter
    def id(self, id: int):
        if self._id is None:
            assert id >= 0
            assert id not in Actor._id_set
            self._id = id
        else:
            raise ValueError('id is immutable')

    def __str__(self):
        return f"Vehicle: {self.id}"

    def __eq__(self, other):
        return self.id == other.id

    def __ne__(self, other):
        return not self.__eq__(other)

    def __hash__(self):
        return hash(self.id)


class Vehicle(Actor):
    def __init__(self, id: int, states: Dict[int, CurvState],
                 length=None, width=None, is_ego=False, planner_kwargs: Optional[Dict[str, Any]] = None):
        if length is not None and width is not None:
            shape = Rectangle(length=length, width=width)
        else:
            shape = None

        super().__init__(id, actor_type=ObstacleType.CAR, shape=shape, is_ego=is_ego, planner_kwargs=planner_kwargs)
        self.states: Dict[int, CurvState] = states
        self.ref_lane = None

    @classmethod
    def init_constraint_mode(cls, id: int, conf: ScenarioParamsBase, is_ego: bool = False,
                             planner_kwargs: Optional[Dict[str, Any]] = None):
        slots_lon = StateLongitudinal.__slots__[:conf.sys_lon_nx]
        slots_lat = StateLateral.__slots__[:conf.sys_lat_nx]
        states = {}
        for t in range(conf.t_f):
            states[t] = CurvState(StateLongitudinal(**{s: Variable(float, name=s + str(t)) for s in slots_lon}),
                                  StateLateral(**{s: Variable(float, name=s + str(t)) for s in slots_lat}))

        return cls(id, states, is_ego=is_ego, planner_kwargs=planner_kwargs)

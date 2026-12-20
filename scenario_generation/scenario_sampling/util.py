import enum
from collections.abc import Iterator
from typing import Tuple, Union, Optional, Dict


@enum.unique
class ApplyConstraintsMode(enum.Enum):
    shortest_path = 0
    polytope_intersection = 1


@enum.unique
class ConstraintTypeExt(enum.Enum):
    LONGITUDINAL_CURVILINEAR_VELOCITY = 'v_s'
    LATERAL_CURVILINEAR_VELOCITY = 'v_d'
    # copied from ConstraintType (commonroad_monitor), since extension of enums not possible:
    LONGITUDINAL_CURVILINEAR_POSITION = 's'
    LATERAL_CURVILINEAR_POSITION = 'd'
    X_CARTESIAN_POSITION = 'x'
    Y_CARTESIAN_POSITION = 'y'
    VELOCITY = 'v'
    ORIENTATION = 'theta'
    ACCELERATION = 'a'


class SamplingDirection(enum.IntEnum):
    BACKWARD = -1
    FORWARD = 1


class CycleActorGenerator(Iterator):
    """
    Returns next actor and completed time step in cyclic order for n_time_steps cycles. Returns None as last value.
    Not implemented as a generator to support multiprocessing.
    """
    def __init__(self, order, max_time_steps):
        self.order = order
        self.max_time_steps = max_time_steps
        self.t = -1
        self.i = 0
        self.j = len(order)

    @property
    def prev_actor(self):
        return self.order[self.i-2]

    def __next__(self) -> Tuple[Optional[int], int]:
        if self.t >= self.max_time_steps:
            raise StopIteration
        if self.i == self.j:
            self.t += 1
            self.i = 0
            if self.t >= self.max_time_steps:
                return None, self.t
        self.i += 1
        return self.order[self.i-1], self.t


class CycleActorGeneratorBackward(Iterator):
    """
    Returns next actor and completed time step in cyclic order for n_time_steps cycles. Returns None as last value.
    Not implemented as a generator to support multiprocessing.
    """
    def __init__(self, order, max_time_steps):
        self.order = order
        self.max_time_steps = max_time_steps
        self.t = max_time_steps
        self.i = 0
        self.j = len(order) - 1

    @property
    def prev_actor(self):
        return self.order[self.i-2]

    def __next__(self) -> Union[Tuple[int, int], Tuple[None, None]]:
        if self.t < 0:
            raise StopIteration
        self.i += 1
        if self.i == self.j:
            self.t -= 1
            if self.t < 0:
                return None, None
        return self.order[self.i-1], self.t


def compute_reachset_areas(node: Union) -> Dict[int, float]:
        areas = {}
        for t, reachsets in node.reachsets.items():
            tmp_area = 0.0
            for a, r in reachsets.items():
                tmp_area += r.poly_area

            areas[t] = tmp_area

        return areas


class MctsError(RuntimeError):
    """Superclass for distinguishing different terminal criteria of MCTS rollouts."""
    def __init__(self, *args):
        super().__init__(args)


class FeasibilityError(MctsError):
    def __init__(self, node=None, text=""):
        self.node = node
        super().__init__(text)


class TemplateComplianceError(MctsError):
    def __init__(self, text="Ego planner trajectory not within scenario template!", node=None):
        self.node = node
        super().__init__(text)


class FailureCriterionError(MctsError):
    def __init__(self, node: "HierarchicalNode", text="Found failure of ego planner!"):
        self.node = node
        super().__init__(text)


class FalsificationError(RuntimeError):
    def __init__(self, *args):
        super().__init__(args)
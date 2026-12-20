from functools import lru_cache
from typing import Optional, List, Set

import numpy as np
from commonroad.common.util import Interval
from scenario_generation.abstract_scenarios.predicates import Relation


class Scene:
    def __init__(self, scene_id, duration_range: Interval, relations=None, failure_conditions=None,
                 prev_scenes=set(), next_scenes=set(),
                 description: Optional[str] = None):
        self.scene_id = scene_id
        self.duration_range: Interval = duration_range
        self._relations: List[Relation] = []
        if relations is not None:
            self.add_relations(relations)
        self._failure_conditions = []
        if failure_conditions is not None:
            self.add_failure_conditions(failure_conditions)

        # feasible scene transitions
        self.prev_scenes: Set[int] = prev_scenes
        self.next_scenes: Set[int] = next_scenes
        self.description = description

    @lru_cache()
    def duration_range_int(self, dt: float):
        """From absolute duration to time_steps"""
        return Interval(max(1, int(np.floor(self.duration_range.start/dt))),
                        max(1, int(np.ceil(self.duration_range.end/dt))))

    @property
    def relations(self) -> List[Relation]:
        return self._relations

    @relations.setter
    def relations(self, predicates):
        raise PermissionError("Set relations via scene.add_relations()")

    @property
    def failure_conditions(self) -> List[Relation]:
        return self._failure_conditions

    @failure_conditions.setter
    def failure_conditions(self, predicates):
        raise PermissionError("Set failure_conditions via scene.add_failure_conditions()")

    def _mark_relations(self, relations):
        for r in relations:
            if r.scene_id is None:
                r.scene_id = self.scene_id
            else:
                assert r.scene_id == self.scene_id

    def add_relations(self, relations: List[Relation]):
        self._relations += relations
        self._mark_relations(relations)

    def add_failure_conditions(self, failure_conditions: List[Relation]):
        self._failure_conditions += failure_conditions
        self._mark_relations(failure_conditions)

    def __eq__(self, other):
        return self.scene_id == other.scene_id \
               and np.isclose(self.duration_range.start, other.duration_range.start) \
               and np.isclose(self.duration_range.end, other.duration_range.end) \
               and all(
            str(a) == str(b) for a, b in zip(sorted(self.relations, key=str), sorted(other.relations, key=str)))

    def __ne__(self, other):
        return not self.__eq__(other)

    def __le__(self, other):
        return True if self.scene_id < other.scene_id else False

    def __lt__(self, other):
        return True if self.scene_id <= other.scene_id else False

    def __ge__(self, other):
        return not self.__le__(other)

    def __gt__(self, other):
        return not self.__lt__(other)

    def __hash__(self):
        return hash((self.scene_id, *self.relations))

    def __str__(self):
        return f"{self.scene_id}: Duration Range: ({self.duration_range.start:.2f}, {self.duration_range.end:.2f}) " \
               f"Relations: {sorted([str(r) for r in self._relations])}," \
               f"Description: {self.description if self.description else ''}"

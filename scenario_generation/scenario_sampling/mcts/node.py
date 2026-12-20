"""Interface between the scenario hierarchy and tree search."""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple, Type, Union

from commonroad.common.util import Interval
from .logger import NodeStatType


class MCTSNode(ABC):
    """A search state at one level of the scenario hierarchy."""

    @property
    @abstractmethod
    def value(self):
        """Identify node either through a float value or other kind of data"""
        raise NotImplementedError

    @abstractmethod
    def simulate(
        self, mcts: "MCTS", return_level: Type["MCTSNode"] = None
    ) -> Union["MCTSNode", Tuple["MCTSNode", List["MCTSNode"]]]:
        """Run simulation until is_terminal without adding nodes to memory.
        :param return_level: simulate until return_level is completed
        :returns terminal node (and possibly other nodes that were created on the fly.
        """
        pass

    def return_level_reached(self, return_level: Type["MCTSNode"]):
        """
        :return: True, if type of return level
        """
        if return_level is not None and self.hierarchy == return_level.hierarchy:
            return True
        else:
            return False

    @abstractmethod
    def find_children(self) -> Union[list, Interval]:
        "Possible successors of this search state"
        return list()

    @property
    @abstractmethod
    def node_u(self) -> "MCTSNode":
        "Possible successors of this search state"
        pass

    @abstractmethod
    def create_child_from_value(self, value):
        raise NotImplementedError

    @property
    @abstractmethod
    def is_terminal(self):
        "Returns True if the node has no children"
        return True

    @abstractmethod
    def reward(self):
        "Assumes `self` is terminal node."
        return 0

    def reward_log(self, node_stats: Dict[NodeStatType, Any]) -> None:
        """Writes node-specific log information to log_dict upon reward calculation"""
        pass

    @abstractmethod
    def __hash__(self):
        "Nodes must be hashable"
        return 123456789

    @abstractmethod
    def __eq__(self, node: "MCTSNode"):
        "Nodes must be comparable"
        return True

    def __str__(self):
        return f"Node {self.__class__.__name__}"

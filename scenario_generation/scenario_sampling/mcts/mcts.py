"""
Based on https://gist.github.com/qpwo/c538c6f73727e254fdc7fab81024f6e1
"""
import glob
import itertools
import os
import time
import traceback
from abc import ABC, abstractmethod
from collections import defaultdict
import math
import random
from typing import Union, Tuple, List, Optional, Dict, Type, Any, Hashable, Set
import dill as pickle

import numpy as np
from commonroad.common.file_reader import CommonRoadFileReader
from commonroad.common.util import Interval
from motion_planners.motion_planner import EgoPlannerNotFoundError
from scenario_generation.common.trajectory import TrajSlotType, StateType
from scenario_generation.scenario_sampling.base_config import ScenarioSamplingParamsBase
import logging

from scenario_generation.scenario_sampling.mcts.logger import MCTSLogger, NodeStatType
# from scenario_generation.scenario_sampling.nodes import LongitudinalNode
from scenario_generation.scenario_sampling.util import FeasibilityError, TemplateComplianceError, FailureCriterionError, \
    MctsError, FalsificationError


class MCTSNode(ABC):
    """
    A representation of a single board state.
    MCTS works by constructing a tree of these Nodes.
    Could be e.g. a chess or checkers board state.
    """

    @property
    @abstractmethod
    def value(self):
        """Identify node either through a float value or other kind of data"""
        raise NotImplementedError

    # @abstractmethod
    # def fix(self):
    #     return None

    @abstractmethod
    def simulate(self, mcts: "MCTS", return_level: Type["MCTSNode"] = None) -> Union[
        "MCTSNode", Tuple["MCTSNode", List["MCTSNode"]]]:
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
        "All possible successors of this board state"
        return list()

    @property
    @abstractmethod
    def node_u(self) -> "MCTSNode":
        "All possible successors of this board state"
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


class MCTS:
    """
    Monte Carlo tree searcher. First rollout the tree then choose a move.
    """

    def __init__(self, conf=ScenarioSamplingParamsBase()):
        # MCTS parameters
        # progressive widening
        self.use_pw: bool = conf.mcts_use_pw
        self.pw_C: float = conf.mcts_pw_C
        self.pw_alpha: float = conf.mcts_pw_alpha
        # self.pw_delete_node_threshold: float = conf.mcts_pw_delete_node_threshold
        # others
        self.Q_update_policy = conf.Q_update_policy

        # init
        self.root: Optional["HierarchicalNode"] = None
        self.Q = defaultdict(lambda: 0.0)  # total reward of each node
        self.N = defaultdict(lambda: 0)  # total visit count for each node
        # children of each node: _children[node][param]
        self._children: Dict[MCTSNode, Dict[Hashable, MCTSNode]] = defaultdict(dict)
        self.exploration_weight = conf.mcts_exploration_weight
        # children dicts, called as attr[node]
        self._expanded_nodes = set()
        # collects type of parameters of children, either "list", "interval", "interval_int"
        self._children_type: Dict[MCTSNode, str] = dict()
        # collects indices of unexplored self._children_params[node]
        self._unexplored_child_param: Dict[MCTSNode, Union[Interval, List[Hashable]]] = dict()
        # collects infeasible nodes
        self._removed_child_param: Dict[MCTSNode, Set[Hashable]] = defaultdict(set)
        self.conf: ScenarioSamplingParamsBase = conf
        self.logger = MCTSLogger(conf.logging_level)

        # nodes which have been selected at least once for simulation
        self.selected_nodes = set()
        # nodes that have been chosen
        self.chosen_nodes: List[MCTSNode] = []
        self.state_actions_log = StateActionLog()

    @property
    def log(self) -> logging.Logger:
        return self.logger.log

    def pickle_to_file(self, path=""):
        def _delete_unpicklable_obj():
            # TODO: this could be handled better, e.g. by deleting and creating CurvilinearCoordinateSystems on-the-fly
            self.root.scenario_template._reference_paths = {}
            self.root.scenario_template.lane_section_network = None
            self.root.scenario_template.conf.ego_vehicle_planner = type(
                self.root.scenario_template.conf.ego_vehicle_planner)
            # remove file handler from logger
            for h in self.logger.log.handlers:
                self.logger.log.removeHandler(h)
            for h in logging.getLogger("scenario_generation.scenario_sampling").handlers:
                self.logger.log.removeHandler(h)

        for node in self._children:
            if str(node.__class__.__name__) == "SequenceNode":
                node.ego_planner = None

        timestamp = time.strftime("%Y-%m-%d-%H%M%S")
        path_full = os.path.join(path, timestamp)
        os.makedirs(os.path.join(path, timestamp))
        _delete_unpicklable_obj()

        with open(os.path.join(path_full, f"mcts_{timestamp}.pickle"), "wb") as f:
            pickle.dump(self, f)

    @classmethod
    def from_pickle_file(cls, path_full):
        if os.path.isdir(path_full):
            paths = [f for f in glob.glob(os.path.join(path_full, "**/*.pickle"), recursive=True)]
            if not paths:
                raise FileNotFoundError
            path_full = max(paths, key=lambda x: os.path.basename(x))

        with open(path_full, "rb") as f:
            mcts = pickle.load(f)

        if not mcts.conf.scenario_path.startswith("/"):
            path = os.path.join(os.path.dirname(__file__), "../../../", mcts.conf.scenario_path)
        else:
            path = mcts.conf.scenario_path.scenario_path
        sc, _ = CommonRoadFileReader(path).open()
        mcts.root.scenario_template._init_lane_section_network(sc.lanelet_network, map_id=sc.scenario_id)
        assert isinstance(mcts, MCTS)
        return mcts

    def n_children(self, node: MCTSNode):
        """Total number of children (explored and unexplored)"""
        if self._children_type[node] == "interval":
            return max(1, self.n_children_expanded(node))
        else:
            try:
                return self.n_children_expanded(node) + len(self._unexplored_child_param[node])
            except BaseException as e:
                self.log.exception(f"node type: {node.__class__.__name__}")
                raise e

    def n_children_expanded(self, node: MCTSNode):
        """Number of children that have been explored"""
        return len(self._children[node])

    def choose(self, node: MCTSNode):
        "Choose the best successor of node. (Choose a move in the game)"
        n_children = -1
        while n_children < 0:
            self.log.info(f"Choose {len(self.chosen_nodes) + 1}th node.")
            if node.is_terminal:
                raise RuntimeError(f"choose called on terminal node {node}")

            if node not in self._children.keys():
                raise ValueError("Not in children!")

            def score(n):
                if self.N[n] == 0:
                    return float("-inf")  # avoid unseen moves
                return self.Q[n]  # average reward

            self.chosen_nodes.append(max(self._children[node].values(), key=score))
            if self.chosen_nodes[-1] not in self._children:
                n_children = 0
            else:
                n_children = self.n_children(self.chosen_nodes[-1])

            node = self.chosen_nodes[-1]
            # self._prune_unreachable_nodes(self.chosen_nodes[-1])
        return self.chosen_nodes[-1]

    def do_rollout(self, node: MCTSNode):
        "Make the tree one layer better. (Train for one iteration.)"
        if self.root is None:
            self.root = node

        counter = 0
        max_fails = 5
        failure_reward = 5.0 * self.conf.t_f
        reward = np.nan
        # self.log.info(f"path length: {len(path)}")
        falsified = False
        delete_leaf = False
        terminal_node = None
        leaf = None
        extended_path = []
        path = []
        error = None
        while np.isnan(reward):
            try:
                path, error = self._select(node)
                self.log.debug(f"selected path with length {len(path)}")
                leaf = path[-1]
                if error is not None:
                    self.log.warning(f"Raise error encountered during selection! {error.__class__.__name__}")
                    raise error

                self.selected_nodes.add(path[-1])
                self._expand(leaf)

                terminal_node = None
                extended_path = []

                # extended path contains nodes that were created on-the-fly during simulation
                # (not necessarily all of them are included!)
                self.log.debug(f"start leaf.simulate {leaf.__class__.__name__}")
                res = leaf.simulate(self)
                self.log.debug(f"success leaf.simulate {leaf.__class__.__name__}")
                if type(res) == tuple:
                    terminal_node, extended_path = res
                else:
                    terminal_node = res

                reward = terminal_node.reward()
                if np.isnan(reward):
                    raise FeasibilityError

            except FailureCriterionError as error:
                falsified = True
                self.log.warning(f"Falsification found {counter}:\n" + str(error))
                reward = failure_reward
                terminal_node = error.node

            except EgoPlannerNotFoundError as error:
                falsified = False
                self.log.warning(f"Planner failure found at {error.node.time_fixed}:\n" + str(error))
                reward = error.node.time_fixed * 0.8
                terminal_node = error.node
                if reward == 0.0:
                    delete_leaf = True

            except (TemplateComplianceError, FeasibilityError) as error:
                self.log.warning(f"early {error.__class__.__name__}, try again:\n" + traceback.format_exc())
                if error.node is not None and hasattr(error.node, "time_fixed"):
                    reward = error.node.time_fixed * 0.3
                else:
                    counter += 1
                    if counter > max_fails:
                        reward = 0.0
            except TimeoutError as error:
                raise error
            except BaseException as error:
                if type(error) == FeasibilityError:
                    self.log.warning(f"infeasible node {counter}:\n" + traceback.format_exc())
                else:
                    self.log.warning(f"Unexpected error {counter}:\n" + traceback.format_exc())
                counter += 1
                if counter > max_fails:
                    reward = 0
                    delete_leaf = True

            if np.isnan(reward):
                self.log.info("repeat rollout!")

        assert leaf is not None, f"leaf can only be None if unexpected error during _select, " \
                                 f"error: {error}, len(path)={len(path)}"

        if terminal_node is not None:
            falsified = falsified or terminal_node.is_falsifying

        if falsified:
            self.log.info(f"F4lsification!, reward={reward}, counter={counter}, path={path}")

        self.logger.node_stats[leaf][NodeStatType.falsifying].append(falsified)

        if reward > 0:
            # self.log.info(f"Normalize node   {node.__class__.__name__}")
            # self.log.info(f"Before normalize {reward}")
            reward = self.normalize_reward(reward, terminal_node)
            # self.log.info(f"after  normalize {reward}")
            # raise RuntimeError("Seems to be ill-posed!")
            # print("Reward:", reward)
        self.logger.add_rollout_stats(reward, path=path, terminal_node=terminal_node, falsified=falsified)
        self._backpropagate(path + extended_path, terminal_node, reward)

        if falsified:
            raise FalsificationError

        if reward == 0 and terminal_node is not None:
            if terminal_node.hierarchy < 2:
                raise ValueError(f"{type(terminal_node)} not allowed to fail!")
            if delete_leaf:
                self.delete_node([leaf])

    @staticmethod
    def is_invalid(unexplored_node: Union[MCTSNode, str]):
        return type(unexplored_node) == str and unexplored_node == "invalid"

    def _select(self, node: MCTSNode) -> Tuple[List[MCTSNode], Optional[MctsError]]:
        "Find an unexplored descendent of `node`. If infeasible node encountered, return error as well."
        path = []
        while True:
            self.log.debug(f"append next to path len {len(path)}")
            path.append(node)
            if node not in self.selected_nodes:  # in self._expanded_nodes or not self._children_params[node]:
                # node is either unexplored or terminal
                self.log.debug(f"return unexplored")
                return path, None

            if not self._use_pw_for_node(node):
                self.log.debug(f"enter non-pw")
                unexplored_node = self._get_unexplored_child(node)
                if self.is_invalid(unexplored_node):
                    return path, FeasibilityError(node=node if len(path) > 0 else None,
                                                  text="No new and feasible node found!")

                if unexplored_node is not None:
                    self.log.debug(f"return unexplored node")
                    path.append(unexplored_node)
                    return path, None

            node = self._tree_policy_select(node)
            if node is None:
                self.log.debug(f"Encountered error during creation of node:\n{traceback.format_exc()}")
                return path, FeasibilityError(node=path[-1] if len(path) > 0 else None,
                                              text="No new and feasible node found!")

    def _register_children(self, node: MCTSNode):
        """Register possible actions A(node) of a node."""
        if node not in self._unexplored_child_param:
            children_params = node.find_children()
            self._expanded_nodes.add(node)

            type_tmp = type(children_params)
            if type_tmp == list:
                self._children_type[node] = "list"
                self._unexplored_child_param[node] = children_params
            elif type_tmp == Interval:
                if children_params.start is None:
                    self.delete_node([node])
                    self.log.info(f"delete node without successors")
                    return False

                type_node = node.__class__.__name__
                if type_node == "LongitudinalNode" and node.time_fixed < 0:
                    type_node = "SamplingOrderNode"

                if type_node in ("SamplingOrderNode", "LongitudinalNode"):
                    if self.conf.discretization_interval_single[type_node] \
                            < children_params.length \
                            <= self.conf.discretization_interval_reduced[type_node]:
                        self._children_type[node] = "list"
                        self._unexplored_child_param[node] = [children_params.start + 1e-6,
                                                              0.5 * (children_params.start + children_params.end),
                                                              children_params.end - 1e-6]
                    elif children_params.length <= self.conf.discretization_interval_single[type_node]:
                        self._children_type[node] = "list"
                        self._unexplored_child_param[node] = [0.5 * (children_params.start + children_params.end)]
                    else:
                        if self.use_pw is True:
                            # save continuous interval from which new actions are created on the fly
                            self._children_type[node] = "interval"
                            self._unexplored_child_param[node] = children_params
                        else:
                            # discretize interval to obtain discrete set of actions
                            self._children_type[node] = "list"
                            n_values = self.conf.discretization_levels[type_node]

                            self._unexplored_child_param[node] = list(np.linspace(children_params.start + 1e-6,
                                                                                  children_params.end - 1e-6,
                                                                                  n_values))  # discriz interval
                        # if hasattr(node, "time_fixed") and node.time_fixed >= 0:
                        #     delta = 1.5
                        #     self._unexplored_child_param[node] = list(np.arange(children_params.start,
                        #                                                         children_params.end+1e-6,
                        #                                                         delta))
                        # else:
                        #     self._unexplored_child_param[node] = list(np.linspace(children_params.start,
                        #                                                    children_params.end,
                        #                                                    n_values))

                elif type_node == "TemplateNode":
                    # if self.use_pw is True:
                    #     # save continuous interval from which new actions are created on the fly
                    #     self._children_type[node] = "interval_int"
                    #     self._unexplored_child_param[node] = children_params
                    # else:
                    # discretize interval to obtain discrete set of actions
                    self._children_type[node] = "list"
                    if children_params.length > 15:
                        step = 4
                    elif children_params.length > 10:
                        step = 3
                    else:
                        step = 1

                    self._unexplored_child_param[node] = list(range(children_params.start,
                                                                    children_params.end + 1,
                                                                    step))

                else:
                    raise RuntimeError(f"Unknown type {type_node}!")

                # self._unexplored_child_param[node]
            else:
                raise RuntimeError(f"Unknown children params \"{children_params}\" for node type {type(node)}!")

        assert node in self._children_type  # TODO: remove
        return True

    def get_param_by_parent_and_node(self, parent, node):
        return list(self._children[parent].keys())[list(self._children[parent].values()).index(node)]

    def delete_node(self, nodes: List[MCTSNode], check_parent_removal=True):
        for node in reversed(nodes):
            if node.hierarchy < 2:
                continue
            if node in self._children:
                del self._children[node]

            # delete from children dict, if already registered
            parent = node.node_u
            if parent in self._children and node in self._children[parent].values():
                # param_index = list(self._children[parent].keys())[list(self._children[parent].values()).index(node)]
                param = self.get_param_by_parent_and_node(parent, node)
                check_parent_removal_tmp = self._children_type[parent] == "interval" and check_parent_removal
                try:
                    self._delete_child_by_param(parent, param, check_parent_removal=check_parent_removal_tmp)
                except IndexError:
                    self.log.warning(f"param_index: {param}")
                    self.log.warning(f"self._children[parent].keys():{list(self._children[parent].keys())}")
                    self.log.warning(f"list(self._children[parent].values(){list(self._children[parent].values())}")
                    self.log.warning(
                        f"list(self._children[parent].values()).index(node){list(self._children[parent].values()).index(node)}")

            try:
                del self.Q[node]
                del self.N[node]
            except KeyError:
                # no rewards registered yet
                pass
            self.log.warning(f"delete node {str(node.node_id)}")
            del node

    def _delete_child_by_param(self, node: MCTSNode, param: Hashable, check_parent_removal=True):
        """
        Deletes children
        :param node:
        :param param_index:
        :return: True if node has to be deleted since no children are left
        """
        # del self._children[node][param]
        if not self._use_pw_for_node(node):
            try:
                self._unexplored_child_param[node].remove(param)
                self.log.warning(f"why is this node in _unexplored_child_param_ind? {str(node.__class__.__name__)}")
            except ValueError:
                pass
        # for param_index_tmp in range(list_index, len(self._unexplored_child_param_ind[node])):
        # self._unexplored_child_param_ind[node] = [p_index_tmp if p_index_tmp < param_index else p_index_tmp - 1
        #                                           for p_index_tmp in self._unexplored_child_param_ind[node]]

        try:
            if isinstance(param, np.ndarray):
                self.log.warning(f"unexpected weird numpy parameter: {param}")
                if len(param) == 1:
                    param = [0]
            del self._children[node][param]
        except KeyError:
            self.log.warning(f"deleting node failed for param {param}. Existing params: {self._children[node]}")

        if self._use_pw_for_node(node):
            # set removed parameters on blacklist
            self._removed_child_param[node].add(param)
        elif check_parent_removal is True:
            delete_parent = len(self._children[node]) == 0 and len(self._unexplored_child_param[node]) == 0
            if delete_parent:
                self.delete_node([node])
                return True

        return False

    def _expand(self, node: MCTSNode):
        "Update the `children` dict with the children of `node`"
        if node in self._children:
            return True  # already expanded

        return self._register_children(node)

    def _get_unexplored_child(self, parent_node):
        """Get child which is not instantiated yet"""
        if self._children_type[parent_node] == "list":
            child = None
            while len(self._unexplored_child_param[parent_node]) > 0 and child is None:
                param = random.choice(self._unexplored_child_param[parent_node])
                try:
                    child = self._create_child_node_from_param(parent_node, param)
                except TemplateComplianceError:
                    # Child has to be deleted, since invalid
                    deleted_node = self._delete_child_by_param(parent_node, param)
                    if deleted_node:
                        return "invalid"

            if child is not None:
                return child
            else:
                # return child that has not been simulated
                for n in self._children[parent_node].values():
                    if n not in self.selected_nodes:
                        return n
                # no unexplored child
                return None
        else:
            raise NotImplementedError

    def get_random_child(self, parent_node: MCTSNode):
        """
        Can be called by simulate function of node, so that we store children created during simulation.
        Suggested only for nodes with low branching factors that are likely to be chosen more frequently.
        :param parent_node
        :return:
        """
        has_children = self._register_children(parent_node)
        if not has_children:
            raise TemplateComplianceError

        if self._children_type[parent_node] == "list":
            try:
                param = random.choice(list(self._children[parent_node].keys())
                                      + self._unexplored_child_param[parent_node])
            except IndexError:
                # i.e. no children possible
                raise FeasibilityError

            if param in self._unexplored_child_param[parent_node]:
                return self._create_child_node_from_param(parent_node, param)
            else:
                # print("reuse!")
                return self._children[parent_node][param]
        else:
            raise NotImplementedError(f"type {self._children_type[parent_node]}")

    def _create_child_node_from_param(self, parent_node: MCTSNode, param: Hashable):
        try:

            child = parent_node.create_child_from_value(param)
            if type(param) == tuple and param[0] == "state":
                param = param[2]

            try:
                self._children[parent_node][param] = child
            except TypeError as e:
                self.log.warning(f"weird param {param} for parent node {parent_node}")
                raise e
        finally:
            if not self._use_pw_for_node(parent_node) and param in self._unexplored_child_param[parent_node]:
                self._unexplored_child_param[parent_node].remove(param)

        return child

    def _backpropagate(self, path, terminal_node: Optional[MCTSNode], reward: float):
        "Send the reward back up to the ancestors of the leaf."
        keep_terminal_node = False
        for node in reversed(path):
            if node in self.selected_nodes:
                # TODO: should we count simulated values?
                self.N[node] += 1

                self.Q_update_policy(self.Q, node, self.logger.node_stats, reward)
            keep_terminal_node_tmp = self.logger.add_reward(node, reward, terminal_node)
            keep_terminal_node = keep_terminal_node or keep_terminal_node_tmp

        if str(terminal_node.__class__.__name__) == "LongitudinalNode":
            self.log.debug(f"REWARD {reward}")
            self.state_actions_log.register_node(path[0], terminal_node, reward)

        if keep_terminal_node is False:
            del terminal_node

    def normalize_reward(self, reward, node):
        if str(node.__class__.__name__) == "ConcretizedNode":
            reward = TTC_normalize(reward)
            self.log.debug(f"REWX: ConcretizedNode reward {reward}")
        else:
            # elif str(node.__class__.__name__) == "LongitudinalNode":
            if reward > self.conf.t_f:
                reward = reward / self.conf.t_f
            else:
                reward = 3 * ((reward / self.conf.t_f) ** 1.5)
                self.log.debug(f"REWX: LongitudinalNode reward {reward}")
        # else:
        #     raise ValueError(f"No reward implemented for {str(node.__class__.__name__)}")
        return reward

    def _tree_policy_select(self, node: MCTSNode):
        # self.log.info("select")
        if self._use_pw_for_node(node) and self.n_children_expanded(node) < self.pw_C * self.N[node] ** self.pw_alpha:
            # create new action
            success = False
            trials = 0
            max_trials = 10
            while not success and trials < max_trials:
                trials += 1
                param = self.create_new_action_progressive_widening(node)
                self.log.debug(f"Number of children: {self.n_children_expanded(node)}, create new: {param is not None}")
                if param is not None:
                    # can raise error if infeasible/incompliant node detected!
                    try:
                        self._create_child_node_from_param(node, param)
                        success = True
                    except (MctsError, EgoPlannerNotFoundError):
                        self._removed_child_param[node].add(param)

            if trials >= max_trials and self.n_children_expanded(node) == 0:
                # remove node if no more new and feasible nodes can be created
                self.delete_node([node])
                return None

        self.log.debug(f"N children: {len(self._children[node])}")
        return self._uct_select(node)

    def _uct_select(self, node: MCTSNode):
        "Select a child of node, balancing exploration & exploitation"
        # TODO: see https://github.com/brsynth/RetroPathRL/blob/stable/UCT_policies.py for more choices
        # All children of node should already be expanded:
        # unexplored = {n for n in self._children[node].values() if n not in self._children}
        # n_unex = len(unexplored)
        # if len(unexplored) > 0:
        #     self.log.info(f"{len(unexplored)} unexplored children of node {type(node)}:\n{unexplored}")
        #     # raise AttributeError
        #     return list(unexplored)

        log_N_vertex = math.log(self.N[node]) if self.N[node] > 0 else 0

        def uct(param: int):
            n = self._children[node][param]
            # "Upper confidence bound for trees"
            # print(self.Q[n], self.exploration_weight * math.sqrt(log_N_vertex / max(0.5,self.N[n])))
            # return self.Q[n] / self.N[n] + self.exploration_weight * math.sqrt(
            #     log_N_vertex / self.N[n]
            # )
            # self.log.info(f"\nQ: {self.Q[n]}\n"
            #               f"W: {self.exploration_weight * math.sqrt(log_N_vertex / max(0.5, self.N[n]))}")
            return self.Q[n] + self.exploration_weight * math.sqrt(log_N_vertex / max(0.5, self.N[n]))

        uct_rave_avg = self.state_actions_log.avg_reward

        def uct_cRave(param):
            # n = self._children[node][param_index]
            if str(node.__class__.__name__) == "LongitudinalNode" and node.time_fixed > -1:
                # t0 = time.time()
                action = param  # self._children_params[node][param_index]
                if type(action) == tuple and action[0] == "state":
                    action = action[2]
                uct_c_rave = self.state_actions_log.compute_cRave(node, action, alpha_s=10, alpha_a=2)
                # print("time cRaVe:", time.time()-t0)
            else:
                # print(str(n.__class__.__name__))
                # self.log.info(f"UCT_AVERAGE={uct_rave_avg}")
                uct_c_rave = uct_rave_avg

            if np.isnan(uct_c_rave):
                use_average = not (str(node.__class__.__name__) == "LongitudinalNode" and node.time_fixed > -1)
                if not use_average:
                    state_dist = self.state_actions_log.get_state_action_distances_rewards(node, action)

                self.log.warning(f"URA=nan: {node, param},\n"
                                 f"use average: {use_average},\n"
                                 f"state_dist: {state_dist if not use_average else '-'}")

            uct_res = uct(param)
            if str(node.__class__.__name__) == "LongitudinalNode" and node.time_fixed > -1:
                # self.log.info(f"\nUCT = {uct_res}\nURA = {uct_c_rave}")
                self.logger.add_uct(crave=uct_c_rave, uct=uct_res)

            return uct_res + uct_c_rave

        if self.n_children_expanded(node) == 0:
            return None
        else:
            return self._children[node][max(self._children[node].keys(), key=uct_cRave)]

    def _use_pw_for_node(self, node: MCTSNode):
        """Use pw only on continuous actions spaces"""
        try:
            return self.use_pw and self._children_type[node] == "interval"
        except KeyError:
            try:
                self.selected_nodes.remove(node)
            except:
                pass
            raise ValueError(f"Node {node} not expanded yet!")

    def create_new_action_progressive_widening(self, node: MCTSNode) -> Optional[Hashable]:
        assert self._children_type[node] == "interval"
        interval: Interval = self._unexplored_child_param[node]
        tol = 0.04 * interval.length  # TODO: make configurable
        # avoid sampling existing or similar actions
        param = random.uniform(interval.start, interval.end)
        if any(abs(param - b) < tol for b in self._removed_child_param[node]) \
                or any(abs(param - c) < tol for c in self._children[node]):
            return None
        else:
            return param


def cRave(dists_state_sq, dists_action_sq, rewards, alpha_s=30, alpha_a=5):
    """
    Implements eq. 6 from: A. Couetoux et al., “Continuous Rapid Action Value Estimates,” vol. 20, pp. 19–31, 2011.
    :param dists_state_sq:
    :param dists_action_sq:
    :param rewards:
    :param n_rewards:
    :param alpha_s:
    :param alpha_a:
    :return:
    """
    if rewards is None or len(rewards) == 0:
        return 0
    # print("dists_state_sq", dists_state_sq)
    # print("dists_action_sq", dists_action_sq)
    pdfs = np.exp(-(dists_state_sq / (alpha_s ** 2) + dists_action_sq / (alpha_a ** 2)))
    # print("pdfs", pdfs)
    # print("rewards", rewards)
    c_rave = pdfs.dot(rewards) / np.sum(pdfs)
    # print(f"cRaVe: {c_rave}")
    return c_rave


class StateActionLog:
    def __init__(self):
        # dict of node-level and (state, action) as keys and list of rewards as values
        self.state_action_rewards: Dict[int, Dict[int, List[Tuple[np.ndarray, float, float]]]] = defaultdict(
            lambda: defaultdict(list))
        # self.n_rewards: Dict[int,Dict[Tuple[np.ndarray, float], int]] = \
        #     defaultdict(lambda: defaultdict(lambda: 0))

    @property
    def avg_reward(self):
        rewards = [data[1] for data in itertools.chain.from_iterable(self.state_action_rewards[0].values())]
        return np.average(rewards)

    def register_node(self, init_node, terminal_node: "LongitudinalNode", reward: float):
        actor = terminal_node.prev_actor

        try:
            init_time = init_node.time_fixed
            init_time = max(init_time, 0)
        except:
            init_time = 0

        time_step = terminal_node.time_fixed
        if actor == terminal_node._actor_iterator.order[-1]:
            time_step = time_step - 1

        states = terminal_node.trajectories.get_data_view_by_slots(slots=TrajSlotType.CURVILINEAR_LON.value,
                                                                   with_ego=True)[:terminal_node.time_fixed + 1, :, :]
        actions = terminal_node.trajectories.get_data_view_by_slots(slots=[StateType.lon_a],
                                                                    with_ego=True)[:terminal_node.time_fixed + 1, :, :]
        actor_ids = terminal_node.trajectories.actor_ids
        actor_indices = terminal_node.trajectories.actor_indices(actor_ids)
        for t in range(init_time, time_step + 1):
            for a, a_ind in zip(actor_ids, actor_indices):
                self.state_action_rewards[t][a].append((states[t, :, :], reward, actions[t, a_ind, 0]))

    def get_state_action_distances_rewards(self, node: "LongitudinalNode", action_ref: float):
        state_ref = node.trajectories.get_data_view_by_time_and_slots(node.time_fixed,
                                                                      slots=TrajSlotType.CURVILINEAR_LON.value,
                                                                      with_ego=True)
        assert not np.any(np.isnan(state_ref))
        dists_state_sq = []
        dists_action = []
        rewards = []
        velocity_factor = 50  # squared factor / 2
        for state, reward, action in self.state_action_rewards[node.time_fixed][node.current_actor]:
            # average over actors and weighted sum of distance and velocitie deviation
            dists_state_sq.append(
                np.average(np.square(state_ref - state), axis=0).dot(np.array([0.5, velocity_factor])))
            dists_action.append(action)
            rewards.append(reward)

        # print("dists_state_sq", dists_state_sq)
        # print("dists_state_sq", dists_state_sq)
        if len(rewards) == 0:
            return None, None, None
        else:
            # logging.getLogger("scenario_generation.scenario_sampling").info(f"ACTION_REF: {action_ref}")
            dists_actions_sq = np.square(np.array(dists_action) - action_ref)

            return np.array(dists_state_sq), \
                   dists_actions_sq, \
                   np.array(rewards)

    def compute_cRave(self, node: "LongitudinalNode", action_ref: float, alpha_s, alpha_a):
        return cRave(*self.get_state_action_distances_rewards(node, action_ref), alpha_s, alpha_a)


def TTC_normalize(ttc: float):
    offset = 2
    max_log_value = 0.3
    reward = offset - math.log(ttc)
    reward = max(reward, 0.001)
    reward /= (max_log_value + offset)
    return reward

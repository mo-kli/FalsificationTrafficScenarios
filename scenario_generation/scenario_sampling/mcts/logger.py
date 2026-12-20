import logging
import os.path
from collections import defaultdict
from enum import IntEnum
from typing import Dict, Optional, List

import numpy as np
import psutil
from matplotlib import pyplot as plt


class NodeStatType(IntEnum):
    rewards = 1
    falsifying = 2
    sim_steps = 3
    trajectories = 4
    scenario = 5


class MCTSLogger:
    def __init__(self, logging_level: str):
        self.best_terminal_nodes = {}
        self.path_depths = []
        self.sim_steps = []
        self.all_rewards = []
        self.ram_precent = []
        self.falsified_log = []
        # self.node_order: List["MCTNode"] = []
        self.uct_log = []
        self.node_stats = defaultdict(lambda: defaultdict(list))
        self.sequential_stats = []
        # filled by node when calling node.reward_log()
        self.problem_specific_logs: Dict[str, dict] = defaultdict(dict)
        self.node_references = defaultdict(int)
        self.log: logging.Logger = self._init_logging(logging_level)

    @property
    def best_rewards(self):
        if len(self.all_rewards) > 0:
            return [max(self.all_rewards[:i+1]) for i in range(len(self.all_rewards))]
        else:
            return []

    @property
    def sim_steps_to_failure(self) -> int:
        """
        :returns number of simulation steps until faliure is encountered. -1 if never encountered
        """
        try:
            simulations_to_failure = next(i for i, stat in enumerate(self.sequential_stats)
                                          if stat[NodeStatType.falsifying] is True)
            print("simulations_to_failure", simulations_to_failure)
        except StopIteration:
            return -1

        # for stat in self.sequential_stats[:simulations_to_failure+1]:
        #     print(stat)
        return np.sum([stat[NodeStatType.sim_steps] for stat in self.sequential_stats[:simulations_to_failure+1]])

    def _init_logging(self, logging_level: str):
        logger = logging.getLogger("scenario_generation.scenario_sampling")
        logger.setLevel(level=getattr(logging, logging_level))
        if not logger.hasHandlers():
            # Create handlers
            c_handler = logging.StreamHandler()

            # Create formatters and add it to handlers
            c_format = logging.Formatter('<%(module)s - %(funcName)s> %(message)s')
            c_handler.setFormatter(c_format)

            # Add handlers to the logger
            logger.addHandler(c_handler)

        return logger

    def add_rollout_stats(self, reward, path, terminal_node: Optional["MCTSNode"], falsified: bool):
        self.all_rewards.append(reward)
        self.path_depths.append(len(path))
        self.ram_precent.append(psutil.virtual_memory().percent)

        if terminal_node is None:
            node = path[-1]
        else:
            node = terminal_node

        try:
            sim_steps = node.time_fixed
        except AttributeError:
            sim_steps = 0

        sequential_stats_tmp = {NodeStatType.sim_steps: sim_steps,
                                NodeStatType.falsifying: falsified}

        node.reward_log(sequential_stats_tmp)
        self.sequential_stats.append(sequential_stats_tmp)

    def plot_results(self, save_dir=False):
        self._plot_list(self.best_rewards, title="best rewards", save_dir=save_dir)

        self._plot_list(self.path_depths, title="path depths", save_dir=save_dir)

        all_rewards = np.convolve(self.all_rewards, np.ones(10))
        f = self._plot_list(all_rewards, save_dir=False)
        self._plot_list(self.falsified_log, figure=f, title="all_rewards smoothed", save_dir=save_dir)

        self._plot_list(self.ram_precent, title="ram_precent", save_dir=save_dir)

        if len(self.uct_log) > 0:
            self._scatter_list(np.array(self.uct_log)[:,0], np.array(self.uct_log)[:, 1],
                               title="uct vs crave", save_dir=save_dir)
            self._scatter_list(np.array(self.uct_log)[:, 2], np.array(self.uct_log)[:, 1],
                               title="avg reward vs uct", save_dir=save_dir)

    @staticmethod
    def _plot_list(list_, title="plot", figure=None, save_dir=None):
        if figure is None:
            figure = plt.figure()
        else:
            plt.figure(figure)

        plt.plot(list_)
        plt.title(title)
        if save_dir is None and save_dir is not False:
            plt.show()
        else:
            plt.savefig(os.path.join(save_dir, title + ".svg"))
            plt.close(figure)

        return figure

    def _scatter_list(self, x, y, title="plot", figure=None, save_dir=None):
        if figure is None:
            figure = plt.figure()
        else:
            plt.figure(figure)

        plt.scatter(x, y)
        if save_dir is None and save_dir is not False:
            plt.show()
        else:
            plt.savefig(os.path.join(save_dir, title + ".svg"))
            plt.close(figure)
        return figure

    def add_reward(self, node: "MCTSNode", reward, terminal_node: Optional["MCTSNode"]) -> bool:
        replaced_best_terminal_node = self._add_best_terminal_nodes(node, reward, terminal_node)
        self.node_stats[node][NodeStatType.rewards].append(reward)

        return replaced_best_terminal_node

    def _add_best_terminal_nodes(self, node: "MCTSNode", current_reward: float, terminal_node: "MCTSNode"):
        if len(self.node_stats[node][NodeStatType.rewards]) == 0 or \
                current_reward > np.max(self.node_stats[node][NodeStatType.rewards]):
            if node in self.best_terminal_nodes:
                # eventually clean up previous best terminal node
                self.node_references[self.best_terminal_nodes[node]] -= 1
                if self.node_references[self.best_terminal_nodes[node]] <= 0:
                    del self.best_terminal_nodes[node]
            self.best_terminal_nodes[node] = terminal_node
            self.node_references[terminal_node] += 1

            return True
        return False

    def add_uct(self, uct, avg_reward=np.nan, crave=np.nan):
        self.uct_log.append([uct, crave, avg_reward])

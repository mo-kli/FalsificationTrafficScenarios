import math
import signal
from typing import List, Set

from scenario_generation.common.lanes import LaneID, LaneSectionNetwork


def all_paths_between(lsn: LaneSectionNetwork, from_lane: LaneID, to_lane: LaneID) -> List[List[LaneID]]:
    """
    computes all paths (of lane_ids) where the first lane is from_lane and the last to_lane
    :param lsn:
    :type lsn: LaneSectionNetwork
    :param from_lane:
    :type from_lane: LaneID
    :param to_lane:
    :type to_lane: LaneID
    :return:
    :rtype: List[List[LaneID]]
    """
    queue: List[LaneID] = [from_lane]
    paths: List[List[LaneID]] = [[from_lane, out] for out in lsn.succeeding_lanes(from_lane)]
    visited: Set[LaneID] = set()
    while queue:
        current_lane = queue.pop()
        if current_lane in visited:
            continue
        visited.add(current_lane)
        succeeding_lanes = lsn.succeeding_lanes(current_lane)
        if not succeeding_lanes:
            continue
        queue += succeeding_lanes
        new_paths: List[List[LaneID]] = []
        for path in paths:
            new_paths.append(path)
            if path[-1] == current_lane:
                new_paths += [path + [succeeding] for succeeding in succeeding_lanes]
        paths = new_paths
    return [path for path in paths if path[0] == from_lane and path[-1] == to_lane]


class Timeout:
    def __init__(self, seconds=1, error_message='Timeout'):
        self.seconds = math.ceil(seconds)
        self.error_message = error_message

    def handle_timeout(self, signum, frame):
        raise TimeoutError(self.error_message)

    def __enter__(self):
        signal.signal(signal.SIGALRM, self.handle_timeout)
        signal.alarm(self.seconds)

    def __exit__(self, type, value, traceback):
        signal.alarm(0)
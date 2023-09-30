# This environment is not affiliated with pettingZoo or gym
# I made this to managing participants, observations

import copy
import math
import const
import torch
import numpy as np
import random

def clip(value, min_val, max_val):
    return max(min(max_val, value), min_val)

class Conference():
    def __init__(self, history_size):
        # 0 is (180p, 7.5fps) and 18 is (720p, 30fps)
        self.layer_type = [0, 1, 2, 8, 9, 10, 16, 17, 18]
        self.num_observation_type = 4
        self.history_size = history_size

        self.agent = None
        self.observations = {}

    def setAgent(self, agent):
        self.agent = agent
        return

    def isParticipantExist(self, pid):
        if pid in self.observations:
            return True
        else:
            return False
    
    def addNewParticipant(self, pid):
        # self.participants.append(pid)
        self.observations[pid] = {}

    def removeParticipant(self, pid):
        self.observations.pop(pid)

    def updateObservation(self, pid, oppo_pid, obs_type, obs_val):
        if oppo_pid not in self.observations[pid]:
            self.observations[pid][oppo_pid] = {}
            for typ in const.OBSERVATIONS:
                self.observations[pid][oppo_pid][typ] = [0.0 for _ in range(self.history_size)]

        if obs_type == "prev_throughput":
            self.observations[pid][oppo_pid][obs_type] = copy.deepcopy(self.observations[pid][oppo_pid]['throughput'])
        else:
            clipped_val = clip(obs_val, const.OBSERVATIONS_RANGE[obs_type][0], const.OBSERVATIONS_RANGE[obs_type][1]) if const.OBSERVATIONS_RANGE[obs_type] else obs_val
            self.observations[pid][oppo_pid][obs_type].append(clipped_val)
            self.observations[pid][oppo_pid][obs_type].pop(0)

    def getObservation(self, pid, oppo_pid):
        return self.observations[pid][oppo_pid]
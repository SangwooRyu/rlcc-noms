import os
import json
import scienceplots
import shap
import const
import random

import torch
from torch import nn
from torch.distributions import Categorical
import numpy as np

from ppo_conv.PPO_agent import PPO_Conv

import matplotlib.pyplot as plt
plt.style.use(['science','ieee', 'no-latex'])
plt.rcParams.update({'font.size': 12})
plt.rcParams.update({"font.family": "Times New Roman"})

class Model(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Model, self).__init__()
        num_features = state_dim[0]
        num_conv_channels = 64
        linear_layer_size = 64
        conv_kernel_size = 3
        linear_input_size = num_conv_channels * (state_dim[1] - 2 * conv_kernel_size + 2)

        self.actor = nn.Sequential(
            nn.Conv1d(in_channels=num_features, out_channels=num_conv_channels, kernel_size=conv_kernel_size, stride=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=num_conv_channels, out_channels=num_conv_channels, kernel_size=conv_kernel_size, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(linear_input_size, linear_layer_size),
            nn.ReLU(),
            nn.Linear(linear_layer_size, 9),
            nn.Softmax(dim=-1)	 # For discrete actions, we use softmax policy
        )
        self.critic = nn.Sequential(
            nn.Conv1d(in_channels=num_features, out_channels=num_conv_channels, kernel_size=conv_kernel_size, stride=1),
            nn.ReLU(),
            nn.Conv1d(in_channels=num_conv_channels, out_channels=num_conv_channels, kernel_size=conv_kernel_size, stride=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(linear_input_size, linear_layer_size),
            nn.ReLU(),
            nn.Linear(linear_layer_size, 1)
        )

    def forward(self, state):
        action_probs = self.actor(state)
        # dist = Categorical(action_probs)
        # action = dist.sample()
        # action_logprob = dist.log_prob(action)

        return action_probs

if __name__ == "__main__":
    target_model = './model/ppo_2023_09_30_20_43_28.pth'

    state_dim = (const.NUM_OBSERVATION_TYPE, const.HISTORY_SIZE)

    filename = 'result_sa_pair_20231012-153345'
    filepath = f"./result/test/sa_pair/{filename}.json"

    with open(filepath, "r") as data_json:
        data = json.load(data_json)

    state_log = []
    action_log = []
    sum_shap = np.zeros((const.ACTION_DIM, state_dim[0], state_dim[1]))
    sum_shap_all = np.zeros((state_dim[0], state_dim[1]))
    action_freq = [0] * const.ACTION_DIM

    obs = []

    for p1 in data:
        for p2 in data[p1]:
            seq = data[p1][p2][100: -100]
            for idx, pair in enumerate(seq):
                single_obs = []
                for i in range(2, state_dim[0]):
                    single_obs.append(pair[0][state_dim[0] * i + state_dim[1] - 1])
                obs.append(single_obs)

                state = pair[0]
                action = pair[1]
                state_re = np.array(state).reshape(state_dim[0], state_dim[1])
                state_log.append(state_re)
                action_log.append(action)
                action_freq[action] += 1

    agent = PPO_Conv(state_dim, const.ACTION_DIM, target_model)
    model = Model(state_dim, 9)
    model.load_state_dict(agent.policy.state_dict())

    num_sample = 10000
    sampled_idx = random.sample(range(len(state_log)), num_sample)
    
    sampled_state = [state_log[i] for i in sampled_idx]
    sampled_action = [action_log[i] for i in sampled_idx]
    sampled_obs = [obs[i] for i in sampled_idx]

    sampled_state = torch.Tensor(np.array(sampled_state))

    explainer = shap.DeepExplainer(model, sampled_state)
    shap_values = explainer.shap_values(sampled_state)

    summary_shap = []
    for i in range(num_sample):
        action = sampled_action[i]
        single_shap = shap_values[action][i]
        per_feature = np.zeros(state_dim[0] - 2)
        for j in range(state_dim[0] - 2):
            per_feature[j] = np.sum(shap_values[action][i][j + 2])
        summary_shap.append(np.array(per_feature))

    exp = shap.Explanation(summary_shap, feature_names=['Loss Rate', 'RTT', 'Jitter'], data=np.array(sampled_obs))

    shap.plots.beeswarm(exp)
    plt.savefig("SHAP_dist_beeswarm.png")
    plt.clf()

    shap.plots.bar(exp)
    plt.savefig("SHAP_dist_bar.png")
    plt.clf()

    shap_mag_avg = np.zeros(state_dim[0] - 2)
    summary_shap = np.array(summary_shap)
    for i in range(len(summary_shap)):
        shap_mag_avg += np.absolute(summary_shap[0])
    summary_shap /= len(summary_shap)
    print(shap_mag_avg)     # [3.35360375 739.29962004 205.29313013]
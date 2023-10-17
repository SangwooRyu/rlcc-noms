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
import matplotlib.pyplot as plt

from ppo_conv.PPO_agent import PPO_Conv

import warnings
warnings.filterwarnings('ignore') 

plt.style.use(['science','ieee', 'no-latex'])
plt.rcParams.update({'font.size': 20})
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

    obs = [[] for i in range(state_dim[0])]

    p1 = list(data.keys())[0]
    p2 = list(data[p1].keys())[0]

    seq = data[p1][p2][100: -100]

    for idx, pair in enumerate(seq):
        for i in range(state_dim[0]):
            obs[i].append(pair[0][state_dim[0] * i + state_dim[1] - 1])

        state = pair[0]
        action = pair[1]
        state_re = np.array(state).reshape(state_dim[0], state_dim[1])
        state_log.append(state_re)
        action_log.append(action)
        action_freq[action] += 1

        # if idx > 20:
        #     break

    num_state = len(state_log)

    agent = PPO_Conv(state_dim, const.ACTION_DIM, target_model)
    model = Model(state_dim, 9)
    model.load_state_dict(agent.policy.state_dict())

    state_log = torch.Tensor(np.array(state_log))

    explainer = shap.DeepExplainer(model, state_log)
    shap_values = explainer.shap_values(state_log)

    per_feature_arr = [[] for i in range(state_dim[0])]

    for i in range(num_state):
        per_feature = np.zeros(state_dim[0])
        action = action_log[i]
        for j in range(state_dim[0]):
            per_feature_arr[j].append(np.sum(shap_values[action][i][j]))

    norm = plt.Normalize(vmin=-1, vmax=1) # define color scala between -1 and +1 (like the agents action space)  

    # Denormalize RTT
    obs[3] = (np.array(obs[3]) * (const.OBSERVATIONS_RANGE['rtt'][1] - const.OBSERVATIONS_RANGE['rtt'][0]) + const.OBSERVATIONS_RANGE['rtt'][0]).tolist()
    # Denormalize jitter
    obs[4] = (np.array(obs[4]) * (const.OBSERVATIONS_RANGE['jitter'][1] - const.OBSERVATIONS_RANGE['jitter'][0]) + const.OBSERVATIONS_RANGE['jitter'][0]).tolist()
        
    fig = plt.figure(figsize=(10,10))
    gs = fig.add_gridspec(state_dim[0] - 2, hspace=0)
    axs = gs.subplots(sharex=True, sharey=False)

    feature_name = ['Loss Rate', 'RTT', 'Jitter']

    for i in range(state_dim[0] - 2):
        axs[i].scatter(range(0,len(per_feature_arr[i + 2])), obs[i + 2], c=per_feature_arr[i + 2], cmap='coolwarm', norm=norm, s=15)
        axs[i].set_ylabel(feature_name[i])

    axs[2].set_xlabel('Timestamp')
    
    fig.savefig("SHAP_value.png", dpi=300, bbox_inches='tight')
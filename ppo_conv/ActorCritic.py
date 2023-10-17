#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
from torch import nn
from torch.distributions import Categorical
import numpy as np


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(ActorCritic, self).__init__()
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
        value = self.critic(state)
        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        action = dist.sample()
        action_logprob = dist.log_prob(action)

        return action, action_logprob, value

    def evaluate(self, state, action):
        value = self.critic(state)
        action_probs = self.actor(state)
        dist = Categorical(action_probs)
        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()

        return action_logprobs, torch.squeeze(value), dist_entropy

    def act(self, state):
        action_probs = self.actor(state)
        action = torch.argmax(action_probs)

        return action
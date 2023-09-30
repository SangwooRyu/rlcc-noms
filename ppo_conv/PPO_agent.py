#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import torch
import numpy as np
import time
from torch import nn

from .ActorCritic import ActorCritic
from .PPO_const import *

class PPO_Conv:
    def __init__(self, state_dim, action_dim, model_path, use_gae=False):
        self.lr_actor = LR_ACTOR
        self.lr_critic = LR_CRITIC
        self.ppo_clip = PPO_CLIP
        self.ppo_epoch = K_EPOCHS
        self.use_gae = use_gae
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.model_path = model_path

        self.device = "cpu"

        self.policy = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = torch.optim.Adam([
                {'params': self.policy.actor.parameters(), 'lr': self.lr_actor},
                {'params': self.policy.critic.parameters(), 'lr': self.lr_critic}
            ])

        if model_path:
            self.policy.load_state_dict(torch.load(model_path))
            print(f"--- model loaded from {model_path}")

        self.policy_old = ActorCritic(state_dim, action_dim).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())

    def select_action(self, state, storage, is_train):
        with torch.no_grad():
            if is_train:
                state = torch.FloatTensor(state.reshape(1, self.state_dim[0], self.state_dim[1])).to(self.device)
                action, action_logprobs, value = self.policy_old.forward(state)

                storage.logprobs.append(action_logprobs)
                storage.values.append(value)
                storage.states.append(state)
                storage.actions.append(action)
            else:
                state = torch.FloatTensor(state.reshape(1, self.state_dim[0], self.state_dim[1])).to(self.device)
                action = self.policy_old.act(state)
        return action.item()

    def get_value(self, state):
        state = torch.FloatTensor(state.reshape(1, self.state_dim[0], self.state_dim[1])).to(self.device)
        return self.policy_old.critic(state)

    def update(self, storage, state):
        storage.values.pop()
        next_value = self.get_value(state)
        storage.compute_returns(next_value, GAMMA)
        cum_reward_mov = storage.returns[0].item()
        cum_reward_all = sum(storage.rewards)

        ## UPDATE ##
        episode_policy_loss = 0
        episode_value_loss = 0
        if self.use_gae:
            raise NotImplementedError
        rewards = torch.tensor(storage.returns).detach()
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-5)

        old_states = torch.squeeze(torch.stack(storage.states).to(self.device), 1).detach()
        old_actions = torch.squeeze(torch.stack(storage.actions).to(self.device), 1).detach()
        old_action_logprobs = torch.squeeze(torch.stack(storage.logprobs), 1).to(self.device).detach()
        old_values = torch.squeeze(torch.stack(storage.values).to(self.device), 1).detach()
        old_returns = torch.squeeze(torch.stack(storage.returns), 1).to(self.device).detach()

        advantages = rewards - old_values

        for t in range(self.ppo_epoch):
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)
            ratios = torch.exp(logprobs - old_action_logprobs)

            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1-self.ppo_clip, 1+self.ppo_clip) * advantages
            # Actor loss
            policy_loss = -torch.min(surr1, surr2)
            # Critic loss
            value_loss = 0.5 * (state_values - rewards).pow(2).mean()
            loss = policy_loss + value_loss - ENT_COEFF * dist_entropy

            self.optimizer.zero_grad()
            loss.mean().backward()
            self.optimizer.step()
            episode_policy_loss += policy_loss.mean().detach()
            episode_value_loss += value_loss.mean().detach()

        self.policy_old.load_state_dict(self.policy.state_dict())
        ## UPDATE_END ##

        policy_loss = episode_policy_loss / self.ppo_epoch
        value_loss = episode_value_loss / self.ppo_epoch

        storage.clear_storage()
        print(f"--------------------\n"
            f"Network updated: policy_loss: {policy_loss}, val_loss: {value_loss}\n"
            f"--------------------\n")
        sys.stdout.flush()
        
        return cum_reward_mov, cum_reward_all, policy_loss.item(), value_loss.item()

    def save_model(self, data_path):
        torch.save(self.policy.state_dict(), '{}ppo_{}.pth'.format(data_path, time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())))

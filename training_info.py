import os
import time
import json
import scienceplots
import os
import matplotlib.pyplot as plt
import numpy as np

plt.style.use(['science','ieee', 'no-latex'])
plt.rcParams.update({'font.size': 12})
plt.rcParams.update({"font.family": "Times New Roman"})

def moving_average(interval, window_size):
    window = np.ones(int(window_size))/float(window_size)
    return np.convolve(interval, window, 'same')

if __name__ == "__main__":
    filename = ''
    curve_file = f"./result/train/{filename}.json"
    window_size = 100

    with open(curve_file, "r") as data_json:
        data = json.load(data_json)

    x = []
    rewards_moving = []
    rewards_all = []
    policy_loss = []
    value_loss = []

    first_timestamp = data[0][0]

    for idx, r in enumerate(data):
        ts = r[0] - first_timestamp
        while len(x) >= 1 and ts <= x[-1]:
            ts += 1
        x.append(ts)
        rewards_moving.append(r[1])
        rewards_all.append(r[2])
        policy_loss.append(r[3])
        value_loss.append(r[4])

    cnt = range(len(rewards_moving))

    x_cut = x[int(window_size / 2) : int(-window_size / 2)]
    rewards_moving_mv = moving_average(rewards_moving, window_size)[int(window_size / 2) : int(-window_size / 2)]
    rewards_all_mv = moving_average(rewards_all, window_size)[int(window_size / 2) : int(-window_size / 2)]
    policy_loss_mv = moving_average(policy_loss, window_size)[int(window_size / 2) : int(-window_size / 2)]
    value_loss_mv = moving_average(value_loss, window_size)[int(window_size / 2) : int(-window_size / 2)]

    figure, axs = plt.subplots(2, 2, figsize=(20, 16))
    
    line1, = axs[0, 0].plot(x, rewards_moving, label='Average Reward (Moving)')
    line1_1, = axs[0, 0].plot(x_cut, rewards_moving_mv, label='Average Reward (Moving)', color='red', linestyle='-', linewidth='1.5')
    axs[0, 0].set_xlim(0, x[-1] + 100)
    axs[0, 0].set_ylim(min(rewards_moving) - 50, max(rewards_moving) + 50)
    axs[0, 0].set_xlabel('Timestamp')
    axs[0, 0].set_ylabel('Average Reward (Moving)')

    line2, = axs[0, 1].plot(x, rewards_all, label='Average Reward (All)')
    line2_1, = axs[0, 1].plot(x_cut, rewards_all_mv, label='Average Reward (All)', color='red', linestyle='-', linewidth='1.5')
    axs[0, 1].set_xlim(0, x[-1] + 100)
    axs[0, 1].set_ylim(min(rewards_all) - 50, max(rewards_all) + 50)
    axs[0, 1].set_xlabel('Timestamp')
    axs[0, 1].set_ylabel('Average Reward (All)')

    line3, = axs[1, 0].plot(x, policy_loss, label='Policy Loss')
    line3_1, = axs[1, 0].plot(x_cut, policy_loss_mv, label='Policy Loss', color='red', linestyle='-', linewidth='1.5')
    axs[1, 0].set_xlim(0, x[-1] + 100)
    axs[1, 0].set_ylim(min(policy_loss) - 0.1, max(policy_loss) + 0.1)
    axs[1, 0].set_xlabel('Timestamp')
    axs[1, 0].set_ylabel('Policy Loss')

    line4, = axs[1, 1].plot(x, value_loss, label='Value Loss')
    line4_1, = axs[1, 1].plot(x_cut, value_loss_mv, label='Value Loss', color='red', linestyle='-', linewidth='1.5')
    axs[1, 1].set_xlim(0, x[-1] + 100)
    axs[1, 1].set_ylim(min(value_loss) - 0.1, max(value_loss) + 0.1)
    axs[1, 1].set_xlabel('Timestamp')
    axs[1, 1].set_ylabel('Value Loss')

    # plt.ylabel("Average Reward")
    plt.savefig(f'./result/train/{filename}.png', dpi=300, format='png')
    plt.clf()
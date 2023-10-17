import argparse
import copy
import os
import warnings
import time
import json
import numpy as np
import pandas as pd

LAYER_TYPE = [0, 1, 2, 8, 9, 10, 16, 17, 18]
scriptDir = os.path.dirname(os.path.realpath(__file__))

pd.options.display.float_format = '{:,.6f}'.format

def get_summary(data_path):
    with open(data_path, "r") as data_json:
        data = json.load(data_json)

    rolling_window_size = 30

    cnt_all = 0
    cnt_session = 0
    
    recvRate_sum = 0
    recvRate_std = 0
    loss_sum = 0
    loss_std = 0
    rtt_sum = 0
    rtt_std = 0
    jitter_sum = 0
    jitter_std = 0

    layer_freq = [0] * len(LAYER_TYPE)

    for p1 in data:
        for p2 in data[p1]:
            session_data = []
            for states in data[p1][p2]:
                [timestamp, recvRate, lossRate, rtt, jitter, delayGrad, bandwidth, layerIdx] = states[:8]
                if int(layerIdx) not in LAYER_TYPE:
                    continue
                if int(layerIdx) in LAYER_TYPE:
                    layer_freq[LAYER_TYPE.index(int(layerIdx))] += 1
                session_data.append(states[:8])
                cnt_all += 1
            
            df = pd.DataFrame(session_data, columns=['timestamp', 'throughput', 'packet_loss', 'rtt', 'jitter', 'delay_grad', 'bandwidth', 'layer_index'])

            recvRate_sum += df['throughput'].sum()
            loss_sum += df['packet_loss'].sum()
            rtt_sum += df['rtt'].sum()
            jitter_sum += df['jitter'].sum()

            recvRate_std += df['throughput'].rolling(window=rolling_window_size).std().mean()
            loss_std += df['packet_loss'].rolling(window=rolling_window_size).std().mean()
            rtt_std += df['rtt'].rolling(window=rolling_window_size).std().mean()
            jitter_std += df['jitter'].rolling(window=rolling_window_size).std().mean()

            cnt_session += 1

    return recvRate_sum / cnt_all, \
            recvRate_std / cnt_session, \
            loss_sum * 100 / cnt_all, \
            loss_std / cnt_session, \
            jitter_sum / cnt_all, \
            jitter_std / cnt_session, \
            rtt_std / cnt_session, \
            layer_freq

if __name__ == '__main__':
    DIR_PATH = './result/test'
    files = sorted(os.listdir(DIR_PATH))

    print(f'Target Directory: {DIR_PATH}')

    files_stable = []
    files_mixed = []
    files_else = []

    for file in files:
        if os.path.isdir(f"{DIR_PATH}/{file}"):
            continue
        env = file.split('-')[-1][:-5]
        if env == 'stable':
            files_stable.append(file)
        elif env == 'mixed':
            files_mixed.append(file)
        else:
            files_else.append(file)

    print(f'{"Filename" :40}: [RecvRate (std), Loss (std), Jitter (std), RTT std] [Layer Frequency]')

    print('\nSTABLE')
    for file in files_stable:
        if os.path.isdir(f"{DIR_PATH}/{file}"):
            continue
        avg_stats = get_summary(f"{DIR_PATH}/{file}")
        print(f"{file :40}: [{round(avg_stats[0], 6):.6f} ({round(avg_stats[1], 6):.6f}), {round(avg_stats[2], 6):.6f} ({round(avg_stats[3], 6):.6f}), {round(avg_stats[4], 6):.6f} ({round(avg_stats[5], 6):.6f}), {round(avg_stats[6], 6):.6f}] {avg_stats[-1]}")

    print('\nMIXED')
    for file in files_mixed:
        if os.path.isdir(f"{DIR_PATH}/{file}"):
            continue
        avg_stats = get_summary(f"{DIR_PATH}/{file}")
        print(f"{file :40}: [{round(avg_stats[0], 6):.6f} ({round(avg_stats[1], 6):.6f}), {round(avg_stats[2], 6):.6f} ({round(avg_stats[3], 6):.6f}), {round(avg_stats[4], 6):.6f} ({round(avg_stats[5], 6):.6f}), {round(avg_stats[6], 6):.6f}] {avg_stats[-1]}")

    print('\nELSE')
    for file in files_else:
        if os.path.isdir(f"{DIR_PATH}/{file}"):
            continue
        avg_stats = get_summary(f"{DIR_PATH}/{file}")
        print(f"{file :40}: [{round(avg_stats[0], 6):.6f} ({round(avg_stats[1], 6):.6f}), {round(avg_stats[2], 6):.6f} ({round(avg_stats[3], 6):.6f}), {round(avg_stats[4], 6):.6f} ({round(avg_stats[5], 6):.6f}), {round(avg_stats[6], 6):.6f}] {avg_stats[-1]}")
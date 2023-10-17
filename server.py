from flask import Flask, request
from flask_restx import Api, Resource
from flask_cors import CORS

import os
import sys
import ssl
import json
import random
import signal
import argparse
import threading
from datetime import datetime

import torch
import numpy as np

import const
from Conference import Conference
from ppo.storage import Storage
from ppo.PPO_agent import PPO
from ppo_conv.PPO_agent import PPO_Conv

# Global variables
app = Flask(__name__)
CORS(app)
api = Api(app)

conference = None
lock = threading.Lock()
stats = {}
current_idx = {}
storages = {}
timesteps = {}
is_first_rewards = {}
training_status = []
time_taken = []
sa_pair = {}

parser = argparse.ArgumentParser(description='RLCC Server')
parser.add_argument('--is_train', default=False, action=argparse.BooleanOptionalAction)
parser.add_argument('--is_test', default=False, action=argparse.BooleanOptionalAction)
parser.add_argument('--is_collect', default=False, action=argparse.BooleanOptionalAction)
parser.add_argument('--is_random', default=False, action=argparse.BooleanOptionalAction)
parser.add_argument('--use_normalize', default=False, action=argparse.BooleanOptionalAction)
parser.add_argument('--use_ppo_conv', default=False, action=argparse.BooleanOptionalAction)
parser.add_argument('--collect_sa_pair', default=False, action=argparse.BooleanOptionalAction)
parser.add_argument('--model_path', default='')
args = parser.parse_args()

def sigint_handler(sig, frame):
    print("Terminating...")
    sys.exit(0)

def normalize(arr, min_val, max_val):
    arr = np.array(arr)
    normalized = (arr - min_val) / (max_val - min_val) # normalize between 0 and 1
    return normalized.tolist()

def calculateReward(data):
    bw = np.array(data['bandwidth'])
    th = np.array(data['throughput'])
    ideal_th = np.array(data['ideal_throughput'])

    mins = np.minimum(bw, ideal_th)
    reward = -2 * np.absolute(mins - th)
    reward = np.sum(reward)

    return reward

@api.route('/predict')
class Predicter(Resource):
    def post(self):
        if args.is_train: lock.acquire()

        global stats, storages, timesteps, is_first_rewards, reward_curve, sa_pair

        cur_time = datetime.now().timestamp()
        data = request.json
        endpoint_id = data['endpoint_id']
        oppo_list = list(data['video_from'].keys()) # target opponents of the caller
        bw_divided = (data['available_bw'] / 1000000) / len(oppo_list) # in Mbps

        # print(f"From endpoint {data['endpoint_id']}, rtt {data['rtt_ms']}, jitter {data['jitter_ms']}, delay_grad {data['delay_grad_ms']}, bw {bw_divided}")

        if not conference.isParticipantExist(endpoint_id):
            conference.addNewParticipant(endpoint_id)

        if (args.is_collect or args.is_test) and endpoint_id not in stats:
            stats[endpoint_id] = {}
            if args.is_random and endpoint_id not in current_idx:
                current_idx[endpoint_id] = {}

        if args.is_train or args.is_test:
            if endpoint_id not in storages:
                storages[endpoint_id] = {}
            if endpoint_id not in timesteps:
                timesteps[endpoint_id] = {}
            if endpoint_id not in is_first_rewards:
                is_first_rewards[endpoint_id] = {}

        if args.collect_sa_pair and endpoint_id not in sa_pair:
            sa_pair[endpoint_id] = {}

        for p in oppo_list:
            if args.is_train or args.is_test:
                if p not in storages[endpoint_id]:
                    storages[endpoint_id][p] = Storage()
                if p not in timesteps[endpoint_id]:
                    timesteps[endpoint_id][p] = 0
                if p not in is_first_rewards[endpoint_id]:
                    is_first_rewards[endpoint_id][p] = True

            conference.updateObservation(endpoint_id, p, 'bandwidth', bw_divided)
            conference.updateObservation(endpoint_id, p, 'rtt', data['rtt_ms'])
            conference.updateObservation(endpoint_id, p, 'jitter', data['jitter_ms'])
            conference.updateObservation(endpoint_id, p, 'delay_grad', data['delay_grad_ms'])
            conference.updateObservation(endpoint_id, p, 'packet_loss', 0 if data['pkt_recv'] == 0 else data['pkt_lost'] / (data['pkt_recv'] + data['pkt_lost']))
            conference.updateObservation(endpoint_id, p, 'prev_throughput', 0)

            target_idx = 0
            ideal_idx = 0
            if 'allocations' in data['video_from'][p] and 'target' in data['video_from'][p]['allocations']:
                target_idx = data['video_from'][p]['allocations']['target']['target_quality']
            
            if 'allocations' in data['video_from'][p] and 'ideal' in data['video_from'][p]['allocations']:
                ideal_idx = data['video_from'][p]['allocations']['ideal']['ideal_quality']
            
            if 'layers' in data['video_from'][p]:
                target_layers = [eval(i) for i in data['video_from'][p]['layers'] if eval(i) <= target_idx]
                ideal_layers = [eval(i) for i in data['video_from'][p]['layers'] if eval(i) <= ideal_idx]
                if target_layers:
                    target_idx = max(target_layers)
                    conference.updateObservation(endpoint_id, p, 'throughput', data['video_from'][p]['layers'][str(target_idx)]['bitrate'] / 1000000)
                else:
                    conference.updateObservation(endpoint_id, p, 'throughput', 0.0)

                if ideal_layers:
                    ideal_idx = max(ideal_layers)
                    conference.updateObservation(endpoint_id, p, 'ideal_throughput', data['video_from'][p]['layers'][str(ideal_idx)]['bitrate'] / 1000000)
                else:
                    conference.updateObservation(endpoint_id, p, 'ideal_throughput', 0.0)

            else:
                conference.updateObservation(endpoint_id, p, 'throughput', 0.0)

            if args.is_collect or args.is_test:
                if args.collect_sa_pair and p not in sa_pair[endpoint_id]:
                    sa_pair[endpoint_id][p] = []
                if p not in stats[endpoint_id]:
                    stats[endpoint_id][p] = []
                stats[endpoint_id][p].append([cur_time, 
                                                conference.getObservation(endpoint_id, p)['throughput'][-1],
                                                conference.getObservation(endpoint_id, p)['packet_loss'][-1],
                                                conference.getObservation(endpoint_id, p)['rtt'][-1],
                                                conference.getObservation(endpoint_id, p)['jitter'][-1],
                                                conference.getObservation(endpoint_id, p)['delay_grad'][-1],
                                                conference.getObservation(endpoint_id, p)['bandwidth'][-1],
                                                str(target_idx),
                                                conference.getObservation(endpoint_id, p)['ideal_throughput'][-1]])


        # Infer target layer idx and return
        return_obj = {}

        if args.is_random:
            return_obj['useRL'] = 1
            for p in oppo_list:
                if len(stats[endpoint_id][p]) % 10 == 0 or p not in current_idx[endpoint_id]:
                    current_idx[endpoint_id][p] = random.randint(0, 8)
                return_obj[p] = current_idx[endpoint_id][p]
        elif args.is_train or args.is_test:
            return_obj['useRL'] = 1
            for p in oppo_list:
                state_ = []
                for typ in const.TARGET_STATE:
                    single_state = conference.getObservation(endpoint_id, p)[typ]
                    if args.use_normalize and typ != 'bandwidth' and typ != 'ideal_throughput':
                        single_state = normalize(single_state, const.OBSERVATIONS_RANGE[typ][0], const.OBSERVATIONS_RANGE[typ][1]) if const.OBSERVATIONS_RANGE[typ] else single_state
                    # if args.is_test and (typ == 'packet_loss' or typ == 'rtt' or typ == 'jitter'):
                    #     single_state = [random.uniform(0, 1) for i in range(const.HISTORY_SIZE)]
                    state_ += single_state
                state = torch.Tensor(state_)

                if args.is_train:
                    # If invalid throughput (0) is too many, not use for training
                    if conference.getObservation(endpoint_id, p)['ideal_throughput'].count(0.0) >= const.HISTORY_SIZE:
                        return_obj[p] = 0
                        continue

                    # Here select action using RL
                    action_idx = conference.agent.select_action(state, storages[endpoint_id][p], args.is_train)
                    return_obj[p] = action_idx

                    if not is_first_rewards[endpoint_id][p]:
                        reward = calculateReward(conference.getObservation(endpoint_id, p))
                        storages[endpoint_id][p].rewards.append(reward)
                    else:
                        is_first_rewards[endpoint_id][p] = False

                    if timesteps[endpoint_id][p] < const.UPDATE_INTERVAL:
                        timesteps[endpoint_id][p] += 1
                    else:
                        storages[endpoint_id][p].actions.pop()
                        storages[endpoint_id][p].states.pop()
                        storages[endpoint_id][p].logprobs.pop()
                        
                        stime = datetime.now().timestamp()
                        step_reward_mov, step_reward_all, policy_loss, value_loss = conference.agent.update(storages[endpoint_id][p], state)
                        etime = datetime.now().timestamp()
                        update_time = etime - stime
                        time_taken.append(update_time)
                        training_status.append([cur_time, step_reward_mov, step_reward_all, policy_loss, value_loss])

                        timesteps[endpoint_id][p] = 0
                        is_first_rewards[endpoint_id][p] = True

                if args.is_test:
                    stime = datetime.now().timestamp()
                    action_idx = conference.agent.select_action(state, storages[endpoint_id][p], args.is_train)
                    if args.collect_sa_pair:
                        sa_pair[endpoint_id][p].append([state_, action_idx])
                    etime = datetime.now().timestamp()
                    update_time = etime - stime
                    time_taken.append(update_time)
                    return_obj[p] = action_idx
        else:
            return_obj['useRL'] = 0
            for p in oppo_list:
                return_obj[p] = -1

        if args.is_train: lock.release()
        return return_obj

@api.route('/save')
class Collector(Resource):
    def get(self):
        global stats, training_status, sa_pair

        timestr = datetime.now().strftime("%Y%m%d-%H%M%S")

        if args.is_collect:
            lock.acquire()
            print("Saving collected stats..")
            json_obj = json.dumps(stats)
            lock.release()

            filename_ = f"result_stats_{timestr}.json"
            resfile = open(f'./result/collected_data/{filename_}', "w")
            resfile.write(json_obj)
            resfile.close()

        if args.is_train:
            print("Saving model...")
            conference.agent.save_model('./model/')

            print("Saving training infos..")
            lock.acquire()
            json_obj = json.dumps(training_status)
            lock.release()
            filename_ = f"training_info_{timestr}.json"
            resfile = open(f'./result/train/{filename_}', "w")
            resfile.write(json_obj)
            resfile.close()

        if args.is_test:
            lock.acquire()
            print("Saving test stats..")
            json_obj = json.dumps(stats)
            lock.release()

            filename_ = f"result_stats_{timestr}.json"
            resfile = open(f'./result/test/{filename_}', "w")
            resfile.write(json_obj)
            resfile.close()

            if args.collect_sa_pair:
                lock.acquire()
                print("Saving state action pair..")
                json_obj2 = json.dumps(sa_pair)
                lock.release()

                filename_ = f"result_sa_pair_{timestr}.json"
                resfile = open(f'./result/test/{filename_}', "w")
                resfile.write(json_obj2)
                resfile.close()
        
        return {
            'code': 200
        }

@api.route('/clear/<string:id>')
class Cleaner(Resource):
    def get(self, id):
        leaved_id = id
        conference.removeParticipant(leaved_id)
        print(f'Participant {leaved_id} leaved!')


@api.route('/observations')
class Observer(Resource):
    def get(self):
        return_obj = {}
        for pid in conference.observations:
            if pid not in return_obj:
                return_obj[pid] = {}
            for oppo_pid in conference.observations[pid]:
                if oppo_pid not in return_obj[pid]:
                    return_obj[pid][oppo_pid] = {}
                return_obj[pid][oppo_pid] = {
                    'bandwidth': conference.getObservation(pid, oppo_pid)['bandwidth'],
                    'throughput': conference.getObservation(pid, oppo_pid)['throughput'],
                    'ideal_throughput':  conference.getObservation(pid, oppo_pid)['ideal_throughput'],
                }
                
        return {
            'code': 200,
            'observations': return_obj
        }

@api.route('/training_info')
class TrainingInfo(Resource):
    def get(self):
        global training_status

        info = np.array(training_status)

        return_obj = {}
        return_obj['timestamp'] = info[:,0].tolist()
        return_obj['reward_mov'] = info[:,1].tolist()
        return_obj['reward_all'] = info[:,2].tolist()
        return_obj['policy_loss'] = info[:,3].tolist()
        return_obj['value_loss'] = info[:,4].tolist()
                
        return {
            'code': 200,
            'training_info': return_obj
        }

if __name__ == "__main__":
    """ALGO PARAMS"""
    device = "cpu"

    conference = Conference(const.HISTORY_SIZE)

    if args.is_train or args.is_test:
        if args.use_ppo_conv:
            agent = PPO_Conv((const.NUM_OBSERVATION_TYPE, const.HISTORY_SIZE), const.ACTION_DIM, args.model_path)
        else:
            agent = PPO(const.STATE_DIM, const.ACTION_DIM, args.model_path)
        conference.setAgent(agent)

    signal.signal(signal.SIGINT, sigint_handler)

    ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS)
    ssl_context.load_cert_chain(certfile='./cert/cert.crt', keyfile='./cert/cert.key')

    start_timestr = datetime.now().strftime("%Y%m%d-%H%M%S")

    app.run(debug=True, host='0.0.0.0', port=9005, ssl_context=ssl_context, use_reloader=False)
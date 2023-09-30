# This file includes constants

LONG_MAX = 9223372036854775807

LAYER_TYPE = [0, 1, 2, 8, 9, 10, 16, 17, 18]
OBSERVATIONS = [
    'rtt',
    'bandwidth',
    'throughput',
    'jitter',
    'packet_loss',
    'delay_grad',
    'ideal_throughput'
]
OBSERVATIONS_RANGE = {
    'rtt': [0, 1000],
    'bandwidth': [0.0, 5.0],
    'throughput': [0.0, 5.0],
    'jitter': [0.0, 20.0],
    'packet_loss': [0.0, 1.0],
    'delay_grad': [],
    'ideal_throughput': [0.0, 5.0] 
}
TARGET_STATE = [
    'bandwidth',
    'ideal_throughput',
    'packet_loss',
    'rtt',
    'jitter'
]

NUM_OBSERVATION_TYPE = len(TARGET_STATE)
HISTORY_SIZE = 5
UPDATE_INTERVAL = 300

STATE_DIM = NUM_OBSERVATION_TYPE * HISTORY_SIZE
ACTION_DIM = len(LAYER_TYPE)


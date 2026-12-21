# RL-based Congestion Control (RLCC-NOMS)

This repository contains the implementation for the paper
"Towards Effective Reinforcement Learning in Video Conferencing
using Network Status Data and Model Analysis" (NOMS 2024).

## Key Changes

- PPO with fully connected and 1D CNN-based actor-critic networks.
- SHAP-based analysis of learned RL models.

## How to Run

### Training

```bash
python server.py --is_train
```

### Evaluation

```bash
python server.py --is_test --model_path MODEL_PATH
```

### Additional Options

- `--use_normalize`: Enable observation normalization.
- `--use_ppo_conv`: Use the 1D CNN-based PPO model.
- `--is_collect`: Collect network statistics.
- `--collect_sa_pair`: Collect state-action pairs for model analysis.

## Related Repositories

- [RLCC](https://github.com/SangwooRyu/rlcc)
- [RLCC-ADV](https://github.com/SangwooRyu/rlcc-adv)
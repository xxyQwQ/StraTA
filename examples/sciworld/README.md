# SciWorld Environment

## Installation

Install the SciWorld environment in AgentGym:

```bash
cd ./agentgym/agentenv-sciworld
conda create -n sciworld python=3.8
conda activate sciworld
bash ./setup.sh
```

Start the API server:

```bash
conda activate sciworld
sciworld --host 0.0.0.0 --port 36001
```

## Preparation

Register the SciWorld dataset in rLLM:

```bash
export SCIWORLD_API_BASE_URL=http://127.0.0.1:36001
python ./examples/sciworld/prepare_dataset.py
```

Verify the registered dataset:

```bash
export SCIWORLD_API_BASE_URL=http://127.0.0.1:36001
python ./examples/sciworld/check_dataset.py
```

## Training

The entry point for training is `examples.sciworld.launch_trainer`. Refer to the provided scripts in the `examples/sciworld/scripts/` folder for training. We recommend using 8 NVIDIA H100 GPUs for 7B model training.

Conduct training for PPO:

```bash
bash ./examples/sciworld/scripts/train-ppo-sciworld-text-qwen2.5-7b.sh
```

Conduct training for GRPO:

```bash
bash ./examples/sciworld/scripts/train-grpo-sciworld-text-qwen2.5-7b.sh
```

Conduct training for StraTA:

```bash
bash ./examples/sciworld/scripts/train-strata-sciworld-text-qwen2.5-7b.sh
```

## Evaluation

The entry point for evaluation is `examples.sciworld.launch_trainer`. Refer to the provided scripts in the `examples/sciworld/scripts/` folder for evaluation. We recommend using 1 NVIDIA H100 GPU for evaluation.

Conduct evaluation for PPO:

```bash
bash ./examples/sciworld/scripts/evaluate-ppo-sciworld-text-qwen2.5-7b.sh
```

Conduct evaluation for GRPO:

```bash
bash ./examples/sciworld/scripts/evaluate-grpo-sciworld-text-qwen2.5-7b.sh
```

Conduct evaluation for StraTA:

```bash
bash ./examples/sciworld/scripts/evaluate-strata-sciworld-text-qwen2.5-7b.sh
```

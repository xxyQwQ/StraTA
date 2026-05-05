# ALFWorld Environment

## Installation

Install the ALFWorld environment in AgentGym:

```bash
cd ./agentgym/agentenv-alfworld
conda create -n alfworld python=3.9
conda activate alfworld
bash ./setup.sh
```

Start the API server:

```bash
conda activate alfworld
alfworld --host 0.0.0.0 --port 36001
```

## Preparation

Register the ALFWorld dataset in rLLM:

```bash
export ALFWORLD_API_BASE_URL=http://127.0.0.1:36001
python ./examples/alfworld/prepare_dataset.py
```

Verify the registered dataset:

```bash
export ALFWORLD_API_BASE_URL=http://127.0.0.1:36001
python ./examples/alfworld/check_dataset.py
```

## Training

The entry point for training is `examples.alfworld.launch_trainer`. Refer to the provided scripts in the `examples/alfworld/scripts/` folder for training. We recommend using 8 NVIDIA H100 GPUs for 7B model training.

Conduct training for PPO:

```bash
bash ./examples/alfworld/scripts/train-ppo-alfworld-text-qwen2.5-7b.sh
```

Conduct training for GRPO:

```bash
bash ./examples/alfworld/scripts/train-grpo-alfworld-text-qwen2.5-7b.sh
```

Conduct training for StraTA:

```bash
bash ./examples/alfworld/scripts/train-strata-alfworld-text-qwen2.5-7b.sh
```

## Evaluation

The entry point for evaluation is `examples.alfworld.launch_trainer`. Refer to the provided scripts in the `examples/alfworld/scripts/` folder for evaluation. We recommend using 1 NVIDIA H100 GPU for evaluation.

Conduct evaluation for PPO:

```bash
bash ./examples/alfworld/scripts/evaluate-ppo-alfworld-text-qwen2.5-7b.sh
```

Conduct evaluation for GRPO:

```bash
bash ./examples/alfworld/scripts/evaluate-grpo-alfworld-text-qwen2.5-7b.sh
```

Conduct evaluation for StraTA:

```bash
bash ./examples/alfworld/scripts/evaluate-strata-alfworld-text-qwen2.5-7b.sh
```

# WebShop Environment

## Installation

Install the WebShop environment in AgentGym:

```bash
cd ./agentgym/agentenv-webshop
conda env create -n webshop -f ./environment.yml
conda activate webshop
bash ./setup.sh
```

Start the API server:

```bash
conda activate webshop
webshop --host 0.0.0.0 --port 36001
```

## Preparation

Register the WebShop dataset in rLLM:

```bash
export WEBSHOP_API_BASE_URL=http://127.0.0.1:36001
python ./examples/webshop/prepare_dataset.py
```

Verify the registered dataset:

```bash
export WEBSHOP_API_BASE_URL=http://127.0.0.1:36001
python ./examples/webshop/check_dataset.py
```

## Training

The entry point for training is `examples.webshop.launch_trainer`. Refer to the provided scripts in the `examples/webshop/scripts/` folder for training. We recommend using 8 NVIDIA H100 GPUs for 7B model training.

Conduct training for PPO:

```bash
bash ./examples/webshop/scripts/train-ppo-webshop-text-qwen2.5-7b.sh
```

Conduct training for GRPO:

```bash
bash ./examples/webshop/scripts/train-grpo-webshop-text-qwen2.5-7b.sh
```

Conduct training for StraTA:

```bash
bash ./examples/webshop/scripts/train-strata-webshop-text-qwen2.5-7b.sh
```

## Evaluation

The entry point for evaluation is `examples.webshop.launch_trainer`. Refer to the provided scripts in the `examples/webshop/scripts/` folder for evaluation. We recommend using 1 NVIDIA H100 GPU for evaluation.

Conduct evaluation for PPO:

```bash
bash ./examples/webshop/scripts/evaluate-ppo-webshop-text-qwen2.5-7b.sh
```

Conduct evaluation for GRPO:

```bash
bash ./examples/webshop/scripts/evaluate-grpo-webshop-text-qwen2.5-7b.sh
```

Conduct evaluation for StraTA:

```bash
bash ./examples/webshop/scripts/evaluate-strata-webshop-text-qwen2.5-7b.sh
```

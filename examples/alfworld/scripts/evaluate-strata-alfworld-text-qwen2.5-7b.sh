#!/bin/bash
set -ex

export EXPERIMENT_NAME="evaluate-strata-alfworld-text-qwen2.5-7b"
export BASE_CHECKPOINT_DIR="./checkpoints/${EXPERIMENT_NAME}"
export MODEL_PATH="./checkpoints/models/train-strata-alfworld-text-qwen2.5-7b"
export ALFWORLD_API_IP="0.0.0.0"
export ALFWORLD_API_PORT="36001"
export ALFWORLD_API_URL="http://127.0.0.1:36001"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_V1=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_ITERATION_TIMEOUT_S=100000000000

for SEED in 1 2 3; do
    export CHECKPOINT_DIR="${BASE_CHECKPOINT_DIR}/seed-${SEED}"
    export VERL_FILE_LOGGER_PATH="${CHECKPOINT_DIR}/logs.jsonl"

    conda activate alfworld
    alfworld \
        --host ${ALFWORLD_API_IP} \
        --port ${ALFWORLD_API_PORT} \
        > /dev/null 2>&1 &
    ALFWORLD_API_PID=$!
    sleep 30

    conda activate strata
    python3 -m examples.alfworld.launch_trainer \
        +experiment.method=strata \
        data.train_batch_size=16 \
        data.val_batch_size=16 \
        data.max_prompt_length=7168 \
        data.max_response_length=1024 \
        algorithm.adv_estimator=grpo \
        algorithm.gamma=0 \
        algorithm.kl_ctrl.kl_coef=0.001 \
        actor_rollout_ref.hybrid_engine=True \
        actor_rollout_ref.model.path="${MODEL_PATH}" \
        actor_rollout_ref.model.use_remove_padding=True \
        actor_rollout_ref.model.enable_gradient_checkpointing=True \
        actor_rollout_ref.actor.optim.lr=1e-6 \
        actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum \
        actor_rollout_ref.actor.ppo_mini_batch_size=1024 \
        actor_rollout_ref.actor.use_dynamic_bsz=True \
        actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
        actor_rollout_ref.actor.use_kl_loss=False \
        actor_rollout_ref.actor.clip_ratio_high=0.28 \
        actor_rollout_ref.actor.kl_loss_coef=0.001 \
        actor_rollout_ref.actor.kl_loss_type=low_var_kl \
        actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
        actor_rollout_ref.actor.fsdp_config.param_offload=True \
        actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
        actor_rollout_ref.actor.entropy_coeff=0 \
        actor_rollout_ref.actor.checkpoint.save_contents=["hf_model"] \
        actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
        actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
        actor_rollout_ref.rollout.name=vllm \
        actor_rollout_ref.rollout.mode="async" \
        actor_rollout_ref.rollout.enforce_eager=False \
        actor_rollout_ref.rollout.temperature=1.0 \
        actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
        actor_rollout_ref.rollout.n=1 \
        actor_rollout_ref.rollout.val_kwargs.n=1 \
        actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
        actor_rollout_ref.rollout.val_kwargs.top_p=0.8 \
        actor_rollout_ref.rollout.val_kwargs.top_k=20 \
        actor_rollout_ref.ref.fsdp_config.param_offload=True \
        actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
        trainer.critic_warmup=0 \
        trainer.logger=["console","file"] \
        trainer.project_name="strata" \
        trainer.experiment_name="${EXPERIMENT_NAME}" \
        trainer.nnodes=1 \
        trainer.n_gpus_per_node=1 \
        trainer.total_epochs=1 \
        trainer.total_training_steps=200 \
        trainer.test_freq=10 \
        trainer.save_freq=50 \
        trainer.log_episodes=True \
        trainer.val_before_train=True \
        trainer.val_only=True \
        trainer.episode_log_dir="${CHECKPOINT_DIR}" \
        trainer.default_hdfs_dir=null \
        trainer.default_local_dir="${CHECKPOINT_DIR}/models" \
        hydra.run.dir="${CHECKPOINT_DIR}/hydra" \
        rllm.disable_thinking=True \
        rllm.mask_truncated_samples=False \
        rllm.rejection_sample.enable=False \
        rllm.rejection_sample.multiplier=1 \
        rllm.workflow.use_workflow=True \
        rllm.workflow.name=strata_workflow \
        rllm.workflow.n_parallel_tasks=16 \
        rllm.stepwise_advantage.enable=True \
        rllm.stepwise_advantage.mode=per_step \
        +rllm.workflow.workflow_args.env_args.base_url="${ALFWORLD_API_URL}" \
        +rllm.workflow.workflow_args.env_args.num_histories=2 \
        +rllm.workflow.workflow_args.use_length_reward=False \
        +rllm.workflow.workflow_args.use_format_reward=False \
        +rllm.workflow.workflow_args.use_diverse_stras=False \
        +rllm.workflow.workflow_args.use_self_judgment=False \
        +rllm.workflow.workflow_args.num_pre_trajs_per_run=1 \
        +rllm.workflow.workflow_args.num_stras_per_run=1 \
        +rllm.workflow.workflow_args.num_cands_per_stra=1 \
        +rllm.workflow.workflow_args.num_trajs_per_stra=1 \
        +rllm.workflow.workflow_args.max_response_length=1024 \
        +rllm.workflow.workflow_args.lambda_coef=0.5 \
        +rllm.workflow.workflow_args.delta_coef=0.5 \
        +rllm.workflow.workflow_args.kappa_coef=0.1 \
        +rllm.workflow.workflow_args.embed_path="sentence-transformers/all-MiniLM-L6-v2" \
        +rllm.workflow.workflow_args.embed_device="cpu"

    kill ${ALFWORLD_API_PID}
done

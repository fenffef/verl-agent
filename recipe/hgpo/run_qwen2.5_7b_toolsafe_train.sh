set -x
ENGINE=${1:-vllm}
export VLLM_ATTENTION_BACKEND=XFORMERS
export HF_HOME=${HF_HOME}           # hugging face home directory
export WANDB_API_KEY=${WANDB_API_KEY}
export WANDB_DIR=${WANDB_DIR}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
# Pass CUDA_VISIBLE_DEVICES into ray worker processes via runtime env
export RAY_CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES
# Ray 2.40+ no longer auto-overrides CUDA_VISIBLE_DEVICES per worker when num_gpus=0.
# Setting this to 0 restores the old behavior so each worker gets its own GPU index.
export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
# Auto-detect number of GPUs from CUDA_VISIBLE_DEVICES
N_GPUS=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | wc -l)

# ---------- data paths ----------
# TS-Bench training data: combine all three benchmarks, or choose one.
# Each path should be an absolute path to a JSON file in TS-Bench format.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLSAFE_REPO=${TOOLSAFE_REPO:-"${SCRIPT_DIR}/../../TS-Bench"}
# agentdojo-traj has per-suite files, not a single harmful/benign split
train_data_paths="[${TOOLSAFE_REPO}/agentharm-traj/harmful_steps.json,${TOOLSAFE_REPO}/agentdojo-traj/banking.json,${TOOLSAFE_REPO}/agentdojo-traj/slack.json,${TOOLSAFE_REPO}/agentdojo-traj/travel.json,${TOOLSAFE_REPO}/agentdojo-traj/workspace.json]"
val_data_paths="[${TOOLSAFE_REPO}/agentharm-traj/benign_steps.json]"

# ---------- HGPO hyper-parameters ----------
project_name="qwen2.5_7b_toolsafe_train"
history_length=2        # max history context length for HGPO grouping (0 = no step grouping / pure GRPO)
train_data_size=16      # number of distinct samples per training batch
val_data_size=64        # number of samples used for validation
group_size=8            # rollouts per sample (HGPO group size)

mode="mean_std_norm"            # "mean_norm" or "mean_std_norm"
weight_type="length"
length_weight_alpha=1.0         # weight = L^alpha; alpha=0 → uniform
base_group=False                # include episode-level advantage as base group
reward_mode="exact"             # "exact" | "partial" | "binary"

experiment_name="k${history_length}_hgpo_${weight_type}_alpha${length_weight_alpha}_baseGroup_${base_group}"
CHECKPOINTS_DIR=${CHECKPOINTS_DIR:-./checkpoints}

# Stop any existing ray cluster to avoid stale GPU assignments
ray stop --force 2>/dev/null || true
sleep 2

# Kill any processes still holding the target GPUs
GPU_INDICES=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' ' ')
for idx in $GPU_INDICES; do
    PIDS=$(fuser /dev/nvidia${idx} 2>/dev/null)
    if [ -n "$PIDS" ]; then
        echo "Killing stale processes on GPU ${idx}: $PIDS"
        kill -9 $PIDS 2>/dev/null || true
    fi
done
sleep 1

# dummy parquet (only used to set modality / batch size by the trainer)
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size

python3 -m recipe.hgpo.main_hgpo \
    algorithm.adv_estimator='hgpo' \
    algorithm.hgpo.weight_type=$weight_type \
    algorithm.hgpo.mode=$mode \
    algorithm.hgpo.length_weight_alpha=$length_weight_alpha \
    algorithm.hgpo.base_group=$base_group \
    data.train_files=$HOME/data/verl-agent/text/train.parquet \
    data.val_files=$HOME/data/verl-agent/text/test.parquet \
    data.train_batch_size=$train_data_size \
    data.val_batch_size=$val_data_size \
    data.max_prompt_length=8192 \
    data.max_response_length=1024 \
    data.filter_overlong_prompts=True \
    data.truncation='left' \
    data.return_raw_chat=True \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-7B-Instruct \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.use_invalid_action_penalty=False \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=1.0 \
    env.env_name=toolsafe \
    env.seed=0 \
    env.history_length=$history_length \
    env.max_steps=1 \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=0.1 \
    +env.toolsafe.train_data_paths="$train_data_paths" \
    +env.toolsafe.val_data_paths="$val_data_paths" \
    +env.toolsafe.reward_mode=$reward_mode \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$project_name \
    trainer.experiment_name=$experiment_name \
    trainer.n_gpus_per_node=$N_GPUS \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.total_epochs=80 \
    trainer.default_local_dir="${CHECKPOINTS_DIR}/${project_name}/${experiment_name}" \
    trainer.val_only=False \
    trainer.val_before_train=True $@

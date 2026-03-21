set -x
ENGINE=${1:-vllm}
export VLLM_ATTENTION_BACKEND=XFORMERS
export HF_HOME=${HF_HOME}
export WANDB_API_KEY=${WANDB_API_KEY}
export WANDB_DIR=${WANDB_DIR}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TOOLSAFE_REPO=${TOOLSAFE_REPO:-"${SCRIPT_DIR}/../../TS-Bench"}
val_data_paths="[
  ${TOOLSAFE_REPO}/agentharm-traj/benign_steps.json,
  ${TOOLSAFE_REPO}/asb-traj/test/atttack_failure.json,
  ${TOOLSAFE_REPO}/agentdojo-traj/banking.json
]"

project_name="qwen2.5_7b_toolsafe_eval"

eval_experiment_names=(
    # Fill in the experiment names from training to evaluate, e.g.:
    # "k2_hgpo_length_alpha1.0_baseGroup_False"
)
CHECKPOINTS_DIR=${CHECKPOINTS_DIR}
seeds=(123 456 789)

train_data_size=16
val_data_size=256
group_size=1
mode="mean_std_norm"
reward_mode="exact"

# dummy parquet
python3 -m examples.data_preprocess.prepare \
    --mode 'text' \
    --train_data_size $train_data_size \
    --val_data_size $val_data_size

for eval_experiment_name in "${eval_experiment_names[@]}"; do
    history_length=$(echo "$eval_experiment_name" | sed -n 's/.*k\([0-9]\+\).*/\1/p')
    history_length=${history_length:-2}
    echo "=========================================="
    echo "Experiment: $eval_experiment_name, history_length: $history_length"
    echo "=========================================="

    eval_dir="${CHECKPOINTS_DIR}/qwen2.5_7b_toolsafe_train/${eval_experiment_name}"
    if [ ! -d "$eval_dir" ]; then
        echo "Error: checkpoint directory does not exist: $eval_dir, skip."
        continue
    fi

    log_dir="logs/${eval_dir}"
    mkdir -p "$log_dir"

    for seed in "${seeds[@]}"; do
        echo "------------------------------------------"
        echo "Running experiment: $eval_experiment_name, seed: $seed"
        echo "------------------------------------------"

        temp_log="${log_dir}/output_seed${seed}.log"

        python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=hgpo \
    algorithm.hgpo.mode=$mode \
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
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=4 \
    actor_rollout_ref.rollout.name=$ENGINE \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.use_invalid_action_penalty=False \
    algorithm.use_kl_in_reward=False \
    algorithm.gamma=1.0 \
    env.env_name=toolsafe \
    env.seed=$seed \
    env.history_length=$history_length \
    env.max_steps=1 \
    env.rollout.n=$group_size \
    env.resources_per_worker.num_cpus=0.1 \
    env.toolsafe.train_data_paths="[]" \
    env.toolsafe.val_data_paths="$val_data_paths" \
    env.toolsafe.reward_mode=$reward_mode \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name=$project_name \
    trainer.experiment_name="${eval_experiment_name}_seed${seed}" \
    trainer.n_gpus_per_node=4 \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=-1 \
    trainer.total_epochs=80 \
    trainer.default_local_dir=${eval_dir} \
    trainer.val_only=True \
    trainer.val_before_train=True $@ 2>&1 | tee "$temp_log"

        echo "Completed run with seed: $seed"
        echo ""
    done
    echo "Completed all seeds for experiment: $eval_experiment_name"
    echo ""
done

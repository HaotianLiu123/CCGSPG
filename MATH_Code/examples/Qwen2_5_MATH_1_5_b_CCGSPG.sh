set -x
export PYTHONHASHSEED=0
#这个地方follow的是ADARFT的数据集
gsm8k_test_path=data/test_data/gsm8k_test.parquet
math_test_path=data/test_data/math_500.parquet
amc23_test_path=data/test_data/amc23_repeated_8_times.parquet
aime24_test_path=data/test_data/aime24_repeated_8_times.parquet
minerva_test_path=data/test_data/minerva_math.parquet
olympiadbench_test_path=data/test_data/olympiadbench.parquet

#这里用的是uniform的数据
deepscaler_uniform_train_path=data/deepscaler_uniform_train.parquet

train_files="['$deepscaler_uniform_train_path']"
test_files="['$gsm8k_test_path', '$math_test_path', '$amc23_test_path', '$aime24_test_path', '$minerva_test_path', '$olympiadbench_test_path']"

EXP_NAME='NEW_qwen2_5_MATH_1_5b_ccpo_bce_beta_0.5'
OUTPUT_DIR="checkpoints/MATH/${EXP_NAME}"
mkdir -p ${OUTPUT_DIR}

#
# export VLLM_ATTENTION_BACKEND=XFORMERS
python3 -B -m verl.trainer.main_ppo \
    algorithm.adv_estimator="ccpo_bce" \
    actor_rollout_ref.actor.algorithm_name="ccpo_bce" \
    actor_rollout_ref.actor.beta=0.5 \
    actor_rollout_ref.actor.use_kl_loss=False \
    data.save_dir="training_logs_valid/${EXP_NAME}" \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=1024 \
    data.max_prompt_length=1024 \
    data.max_response_length=3000 \
    data.truncation='left' \
    actor_rollout_ref.actor.output_dir_of_record="training_logs/${EXP_NAME}" \
    actor_rollout_ref.model.path=Qwen2.5-Math-1.5B \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=256 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=4024 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger=['console','wandb'] \
    trainer.project_name='MATH' \
    trainer.experiment_name=${EXP_NAME} \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=20 \
    trainer.test_freq=5 \
    trainer.total_epochs=15 $@ 2>&1 | tee ${OUTPUT_DIR}/training_process.log

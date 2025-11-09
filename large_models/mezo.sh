MODEL=${MODEL:-facebook/opt-1.3b}
MODEL_NAME=(${MODEL//\// })
MODEL_NAME="${MODEL_NAME[-1]}"

BS=${BS:-16}  # 减小batch size以降低激活值内存占用（从16降到4）
LR=${LR:-5e-5}
EPS=${EPS:-1e-2}
SEED=${SEED:-0}
TRAIN=${TRAIN:-1000}
DEV=${DEV:-500}
EVAL=${EVAL:-1000}
LOGGING_STEPS=${LOGGING_STEPS:-1}  # 统一的logging频率，可通过环境变量设置
PRECISION=${PRECISION:-fp16}  # 模型精度: fp32, fp16, bf16, fp8, int8
# STEPS=${STEPS:-20000}
STEPS=${STEPS:-4000}
EVAL_STEPS=${EVAL_STEPS:-4000}

# 显存分析参数
PRINT_MEMORY_SUMMARY=${PRINT_MEMORY_SUMMARY:-False}  # 是否打印详细的torch.cuda.memory_summary()
MEMORY_SUMMARY_STEPS=${MEMORY_SUMMARY_STEPS:-100}  # 每多少步打印一次memory_summary（仅在PRINT_MEMORY_SUMMARY=True时生效）
LOG_MEMORY_STATS=${LOG_MEMORY_STATS:-False}  # 是否记录基础显存统计信息

MODE=${MODE:-ft}
EXTRA_ARGS=""
if [ "$MODE" == "prefix" ]; then
    EXTRA_ARGS="--prefix_tuning --num_prefix 5 --no_reparam --prefix_init_by_real_act"
elif [ "$MODE" == "lora" ]; then
    EXTRA_ARGS="--lora"
fi
TAG=mezo-$MODE-$STEPS-$BS-$LR-$EPS-$SEED

# 根据精度设置加载参数和训练参数
PRECISION_ARGS=""
TRAINING_PRECISION=""
case $PRECISION in
    fp32)
        PRECISION_ARGS=""
        PRECISION_TAG="fp32"
        TRAINING_PRECISION=""  # MeZO 通常不需要混合精度训练
        ;;
    fp16)
        PRECISION_ARGS="--load_float16"
        PRECISION_TAG="fp16"
        TRAINING_PRECISION=""  # MeZO 通常不需要混合精度训练
        ;;
    bf16)
        PRECISION_ARGS="--load_bfloat16"
        PRECISION_TAG="bf16"
        TRAINING_PRECISION=""  # MeZO 通常不需要混合精度训练
        ;;
    fp8)
        PRECISION_ARGS="--load_float8"
        PRECISION_TAG="fp8"
        TRAINING_PRECISION=""  # MeZO 通常不需要混合精度训练
        ;;
    int8)
        PRECISION_ARGS="--load_int8"
        PRECISION_TAG="int8"
        TRAINING_PRECISION=""  # INT8 量化不能使用混合精度训练
        ;;
    *)
        echo "Warning: Unknown precision $PRECISION, defaulting to fp16"
        PRECISION_ARGS="--load_float16"
        PRECISION_TAG="fp16"
        TRAINING_PRECISION=""
        ;;
esac

# 生成wandb运行名称，包含MODE和关键参数
WANDB_RUN_NAME="${TASK}-${MODEL_NAME}-mezo-${MODE}-${PRECISION_TAG}-steps${STEPS}-bs${BS}-lr${LR}-eps${EPS}-seed${SEED}"

TASK_ARGS=""
case $TASK in
    # For Copa, ReCoRD, SQuAD, DROP, we set --train_as_classification False; for others, set this flag to True
    CB) # It has <1000 training examples. Only use 100 for dev
        DEV=100
        ;;
    Copa) # It has <1000 training examples. Only use 100 for dev
        DEV=100
        TASK_ARGS="--train_as_classification False"
        ;;
    ReCoRD) 
        TASK_ARGS="--train_as_classification False"
        ;;
    DROP) 
        TASK_ARGS="--train_as_classification False"
        ;;
    SQuAD)
        TASK_ARGS="--train_as_classification False"
        ;;
esac

echo $TAG
echo "WANDB_RUN_NAME: $WANDB_RUN_NAME"
echo "BS: $BS"
echo "LR: $LR"
echo "EPS: $EPS"
echo "SEED: $SEED"
echo "TRAIN/EVAL STEPS: $STEPS/$EVAL_STEPS"
echo "MODE: $MODE"
echo "PRECISION: $PRECISION"
echo "LOGGING_STEPS: $LOGGING_STEPS"
echo "PRINT_MEMORY_SUMMARY: $PRINT_MEMORY_SUMMARY"
echo "MEMORY_SUMMARY_STEPS: $MEMORY_SUMMARY_STEPS"
echo "LOG_MEMORY_STATS: $LOG_MEMORY_STATS"
echo "Extra args: $EXTRA_ARGS $TASK_ARGS"

python run.py \
    --model_name $MODEL \
    --task_name $TASK \
    --output_dir result/$TASK-${MODEL_NAME}-$TAG --tag $TAG --train_set_seed $SEED --num_train $TRAIN --num_dev $DEV --num_eval $EVAL --logging_steps $LOGGING_STEPS \
    --max_steps $STEPS \
    --trainer zo \
    --opt_name vanilla \
    --learning_rate $LR --zo_eps $EPS --per_device_train_batch_size $BS --lr_scheduler_type "constant" \
    --load_best_model_at_end --evaluation_strategy steps --save_strategy steps --save_total_limit 1 \
    --eval_steps $EVAL_STEPS --save_steps $EVAL_STEPS \
    --train_as_classification \
    --gradient_checkpointing \
    --overwrite_output_dir \
    --wandb_project "mezo" \
    --wandb_run_name "$WANDB_RUN_NAME" \
    --use_wandb True \
    --report_to wandb \
    --print_memory_summary $PRINT_MEMORY_SUMMARY \
    --memory_summary_steps $MEMORY_SUMMARY_STEPS \
    --log_memory_stats $LOG_MEMORY_STATS \
    $PRECISION_ARGS \
    $EXTRA_ARGS \
    $TASK_ARGS \
    "$@"

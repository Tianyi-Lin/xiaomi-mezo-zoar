MODEL=${MODEL:-facebook/opt-1.3b}
MODEL_NAME=(${MODEL//\// })
MODEL_NAME="${MODEL_NAME[-1]}"

EPOCH=${EPOCH:-5}
BS=${BS:-8}
LR=${LR:-1e-5}
SEED=${SEED:-0}
TRAIN=${TRAIN:-1000}
DEV=${DEV:-500}
EVAL=${EVAL:-1000}
LOGGING_STEPS=${LOGGING_STEPS:-1}  # 统一的logging频率，可通过环境变量设置
PRECISION=${PRECISION:-fp16}  # 模型精度: fp32, fp16, bf16, fp8, int8
PROFILE_MEMORY=${PROFILE_MEMORY:-false}  # 是否启用显存监控（激活值分析）

MODE=${MODE:-ft}
EXTRA_ARGS=""
if [ "$MODE" == "prefix" ]; then
    EXTRA_ARGS="--prefix_tuning --num_prefix 5 --no_reparam --prefix_init_by_real_act"
elif [ "$MODE" == "lora" ]; then
    EXTRA_ARGS="--lora"
fi

# 添加显存监控参数
if [ "$PROFILE_MEMORY" == "true" ]; then
    EXTRA_ARGS="$EXTRA_ARGS --profile_memory"
fi

TAG=$MODE-$EPOCH-$BS-$LR-$SEED

# 根据精度设置加载参数和训练参数
PRECISION_ARGS=""
TRAINING_PRECISION=""
case $PRECISION in
    fp32)
        PRECISION_ARGS=""
        PRECISION_TAG="fp32"
        TRAINING_PRECISION=""  # 不使用混合精度训练
        ;;
    fp16)
        # 统一使用 FP16 加载模型（节省显存）
        PRECISION_ARGS="--load_float16"
        PRECISION_TAG="fp16"
        # Full FT: FP16 参数不能使用 GradScaler（--fp16），直接 FP16 训练
        # LoRA/Prefix: LoRA 参数是 FP32，可以使用 GradScaler
        if [ "$MODE" == "ft" ]; then
            TRAINING_PRECISION=""  # Full FT: 不使用 --fp16（避免 GradScaler 错误）
        else
            TRAINING_PRECISION="--fp16"  # LoRA/Prefix: 使用 --fp16（LoRA 参数是 FP32）
        fi
        ;;
    bf16)
        # 统一使用 BF16 加载模型
        PRECISION_ARGS="--load_bfloat16"
        PRECISION_TAG="bf16"
        # Full FT: BF16 参数不能使用 GradScaler（--bf16），直接 BF16 训练
        # LoRA/Prefix: LoRA 参数是 FP32，可以使用 GradScaler
        if [ "$MODE" == "ft" ]; then
            TRAINING_PRECISION=""  # Full FT: 不使用 --bf16
        else
            TRAINING_PRECISION="--bf16"  # LoRA/Prefix: 使用 --bf16
        fi
        ;;
    fp8)
        PRECISION_ARGS="--load_float8"
        PRECISION_TAG="fp8"
        # FP8 会降级到 FP16，所以对 Full FT 也不能使用 --fp16
        if [ "$MODE" == "ft" ]; then
            TRAINING_PRECISION=""
        else
            TRAINING_PRECISION="--fp16"
        fi
        ;;
    int8)
        PRECISION_ARGS="--load_int8"
        PRECISION_TAG="int8"
        TRAINING_PRECISION=""  # INT8 量化不能使用混合精度训练（会导致 GradScaler 错误）
        ;;
    *)
        echo "Warning: Unknown precision $PRECISION, defaulting to fp16"
        PRECISION_ARGS="--load_float16"
        PRECISION_TAG="fp16"
        if [ "$MODE" == "ft" ]; then
            TRAINING_PRECISION=""
        else
            TRAINING_PRECISION="--fp16"
        fi
        ;;
esac

# 生成wandb运行名称，包含MODE和关键参数
WANDB_RUN_NAME="${TASK}-${MODEL_NAME}-${MODE}-${PRECISION_TAG}-ep${EPOCH}-bs${BS}-lr${LR}-seed${SEED}"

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
    MultiRC) # Can only fit real bsz = 2 on 80G A100
        GA=$(expr $BS / 2)
        BS=2
        echo "Gradient accumulation: $GA"
        TASK_ARGS="--gradient_accumulation_steps $GA"
        ;;
    ReCoRD) # Can only fit real bsz = 2 on 80G A100
        GA=$(expr $BS / 2)
        BS=2
        echo "Gradient accumulation: $GA"
        TASK_ARGS="--gradient_accumulation_steps $GA --train_as_classification False"
        ;;
    DROP) # Can only fit real bsz = 1 on 80G A100
        GA=$(expr $BS / 1)
        BS=1
        echo "Gradient accumulation: $GA"
        TASK_ARGS="--gradient_accumulation_steps $GA --train_as_classification False"
        ;;
    SQuAD)
        TASK_ARGS="--train_as_classification False"
        ;;
esac

echo $TAG
echo "EANDB_RUN_NAME: $WANDB_RUN_NAME"
echo "EPOCH: $EPOCH"
echo "BS: $BS"
echo "LR: $LR"
echo "SEED: $SEED"
echo "MODE: $MODE"
echo "PRECISION: $PRECISION"
echo "LOGGING_STEPS: $LOGGING_STEPS"
echo "Extra args: $EXTRA_ARGS $TASK_ARGS"

python run.py \
    --model_name $MODEL \
    --task_name $TASK \
    --output_dir result/$TASK-${MODEL_NAME}-$TAG --tag $TAG --train_set_seed $SEED --num_train $TRAIN --num_dev $DEV --num_eval $EVAL --logging_steps $LOGGING_STEPS \
    --trainer regular \
    --learning_rate $LR --num_train_epochs $EPOCH --per_device_train_batch_size $BS \
    --load_best_model_at_end --evaluation_strategy epoch --save_strategy epoch --save_total_limit 1 \
    --train_as_classification \
    --wandb_project "mezo" \
    --wandb_run_name "$WANDB_RUN_NAME" \
    --use_wandb True \
    --report_to wandb \
    --overwrite_output_dir \
    $TRAINING_PRECISION \
    $PRECISION_ARGS \
    $EXTRA_ARGS \
    $TASK_ARGS \
    "$@"

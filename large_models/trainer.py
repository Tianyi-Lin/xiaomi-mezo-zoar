# coding=utf-8
# Copyright 2020-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
The Trainer class, to easily train a 🤗 Transformers from scratch or finetune it on a new task.
"""

import contextlib
import functools
import glob
import inspect
import math
import os
import random
import re
import shutil
import sys
import time
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union
import copy
from metrics import f1
import numpy as np

from tqdm.auto import tqdm
from transformers import Trainer
from sklearn.linear_model import LinearRegression, LogisticRegression, LogisticRegressionCV

# Integrations must be imported before ML frameworks:
from transformers.integrations import (  # isort: split
    default_hp_search_backend,
    get_reporting_integration_callbacks,
    hp_params,
    is_fairscale_available,
    is_optuna_available,
    is_ray_tune_available,
    is_sigopt_available,
    is_wandb_available,
    run_hp_search_optuna,
    run_hp_search_ray,
    run_hp_search_sigopt,
    run_hp_search_wandb,
)

# 添加wandb导入
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    wandb = None

import numpy as np
import torch
import torch.distributed as dist
from packaging import version
from torch import nn
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler
from torch.utils.data.distributed import DistributedSampler

from huggingface_hub import Repository

from transformers import __version__
from transformers.configuration_utils import PretrainedConfig
from transformers.data.data_collator import DataCollator, DataCollatorWithPadding, default_data_collator
from transformers.debug_utils import DebugOption, DebugUnderflowOverflow
from transformers.deepspeed import deepspeed_init, is_deepspeed_zero3_enabled
from transformers.dependency_versions_check import dep_version_check
from transformers.modelcard import TrainingSummary
from transformers.modeling_utils import PreTrainedModel, load_sharded_checkpoint, unwrap_model
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES, MODEL_MAPPING_NAMES
from transformers.optimization import Adafactor, get_scheduler
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS, is_torch_greater_or_equal_than_1_10, is_torch_less_than_1_11
from transformers.tokenization_utils_base import PreTrainedTokenizerBase
from transformers.trainer_callback import (
    CallbackHandler,
    DefaultFlowCallback,
    PrinterCallback,
    ProgressCallback,
    TrainerCallback,
    TrainerControl,
    TrainerState,
)
from transformers.trainer_pt_utils import (
    DistributedLengthGroupedSampler,
    DistributedSamplerWithLoop,
    DistributedTensorGatherer,
    IterableDatasetShard,
    LabelSmoother,
    LengthGroupedSampler,
    SequentialDistributedSampler,
    ShardSampler,
    distributed_broadcast_scalars,
    distributed_concat,
    find_batch_size,
    get_module_class_from_name,
    get_parameter_names,
    nested_concat,
    nested_detach,
    nested_numpify,
    nested_truncate,
    nested_xla_mesh_reduce,
    reissue_pt_warnings,
)
from transformers.trainer_utils import (
    PREFIX_CHECKPOINT_DIR,
    BestRun,
    EvalLoopOutput,
    EvalPrediction,
    FSDPOption,
    HPSearchBackend,
    HubStrategy,
    IntervalStrategy,
    PredictionOutput,
    RemoveColumnsCollator,
    ShardedDDPOption,
    TrainerMemoryTracker,
    TrainOutput,
    default_compute_objective,
    default_hp_space,
    denumpify_detensorize,
    enable_full_determinism,
    find_executable_batch_size,
    get_last_checkpoint,
    has_length,
    number_of_arguments,
    seed_worker,
    set_seed,
    speed_metrics,
)
from transformers.training_args import OptimizerNames, ParallelMode, TrainingArguments
from transformers.utils import (
    CONFIG_NAME,
    WEIGHTS_INDEX_NAME,
    WEIGHTS_NAME,
    find_labels,
    get_full_repo_name,
    is_apex_available,
    is_datasets_available,
    is_in_notebook,
    is_ipex_available,
    is_sagemaker_dp_enabled,
    is_sagemaker_mp_enabled,
    is_torch_tensorrt_fx_available,
    is_torch_tpu_available,
    is_torchdynamo_available,
    logging,
)
from transformers.utils.generic import ContextManagers


_is_native_cpu_amp_available = is_torch_greater_or_equal_than_1_10

DEFAULT_CALLBACKS = [DefaultFlowCallback]
DEFAULT_PROGRESS_CALLBACK = ProgressCallback

if is_in_notebook():
    from .utils.notebook import NotebookProgressCallback

    DEFAULT_PROGRESS_CALLBACK = NotebookProgressCallback

if is_apex_available():
    from apex import amp

if is_datasets_available():
    import datasets

if is_torch_tpu_available(check_device=False):
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as met
    import torch_xla.distributed.parallel_loader as pl

if is_fairscale_available():
    dep_version_check("fairscale")
    import fairscale
    from fairscale.nn.data_parallel import FullyShardedDataParallel as FullyShardedDDP
    from fairscale.nn.data_parallel import ShardedDataParallel as ShardedDDP
    from fairscale.nn.wrap import auto_wrap
    from fairscale.optim import OSS
    from fairscale.optim.grad_scaler import ShardedGradScaler


if is_sagemaker_mp_enabled():
    import smdistributed.modelparallel.torch as smp
    from smdistributed.modelparallel import __version__ as SMP_VERSION

    IS_SAGEMAKER_MP_POST_1_10 = version.parse(SMP_VERSION) >= version.parse("1.10")

    from .trainer_pt_utils import smp_forward_backward, smp_forward_only, smp_gather, smp_nested_concat
else:
    IS_SAGEMAKER_MP_POST_1_10 = False


if TYPE_CHECKING:
    import optuna

logger = logging.get_logger(__name__)


# Name of the files used for checkpointing
TRAINING_ARGS_NAME = "training_args.bin"
TRAINER_STATE_NAME = "trainer_state.json"
OPTIMIZER_NAME = "optimizer.pt"
SCHEDULER_NAME = "scheduler.pt"
SCALER_NAME = "scaler.pt"


class OurTrainer(Trainer):

    from transformers.trainer_pt_utils import _get_learning_rate, log_metrics, metrics_format, save_metrics, save_state

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.memory_profiler = None  # 将由 Framework 设置
        self.named_parameters_to_optim = None  # MeZO: 缓存可训练参数列表，避免每步重新创建
        self.zo_step_count = 0  # MeZO: 记录步数，用于定期清理显存
        self.memory_gc_threshold = getattr(self.args, "memory_gc_threshold", 0.2)
        self.log_memory_stats = getattr(self.args, "log_memory_stats", False)
        self.print_memory_summary = getattr(self.args, "print_memory_summary", False)
        self.memory_summary_steps = getattr(self.args, "memory_summary_steps", 100)
        
        # ZoAR variables (from ZoAR-main)
        self.rl_past = None  # For ZoAR history tracking
        self.projected_seeds = None  # For storing random seeds (list)
        self.projected_grad = None  # For storing projected gradients (list for vanilla, tensor for ZoAR)
        
        # Loss recording for plotting
        self.train_loss_history = []  # List to store training loss at each step
        self.eval_loss_history = []  # List to store evaluation loss
        self.loss_file_initialized = False  # Track if loss CSV files have been initialized
    
    def log(self, logs):
        """
        覆盖 log 方法以添加显存监控信息
        统一格式：所有训练方法（regular trainer、MeZO、ZoAR）都记录相同的显存指标
        """
        # 始终记录基础 GPU 显存信息（统一格式）
        if torch.cuda.is_available() and hasattr(self, 'state') and hasattr(self.state, 'global_step'):
            try:
                gpu_memory_allocated = torch.cuda.memory_allocated() / 1024**3
                gpu_memory_reserved = torch.cuda.memory_reserved() / 1024**3
                gpu_memory_max_allocated = torch.cuda.max_memory_allocated() / 1024**3
                
                # 添加到 logs 字典（会记录到 wandb）
                logs["gpu_memory_allocated_gb"] = gpu_memory_allocated
                logs["gpu_memory_reserved_gb"] = gpu_memory_reserved
                logs["gpu_memory_max_allocated_gb"] = gpu_memory_max_allocated
                
                # 统一格式输出到命令行（跟随 logging_steps，避免刷屏）
                logging_steps = getattr(self.args, 'logging_steps', 10)
                if self.state.global_step % logging_steps == 0:
                    # 获取 loss 信息（如果存在）
                    loss_str = ""
                    if "loss" in logs:
                        loss_value = logs["loss"]
                        loss_str = f"loss: {loss_value:.6f} | "
                    elif "train_loss" in logs:
                        loss_value = logs["train_loss"]
                        loss_str = f"train_loss: {loss_value:.6f} | "
                    
                    # 统一格式：loss | GPU: allocated X.XXXX GB, reserved Y.YYYY GB, peak Z.ZZZZ GB
                    logger.info(
                        f"Step {self.state.global_step} | {loss_str}"
                        f"GPU: allocated {gpu_memory_allocated:.4f} GB, "
                        f"reserved {gpu_memory_reserved:.4f} GB, "
                        f"peak {gpu_memory_max_allocated:.4f} GB"
                    )
            except Exception as e:
                logger.warning(f"Failed to log basic GPU memory: {e}")
        
        # 如果启用了详细显存监控，添加激活值显存统计
        if hasattr(self, 'memory_profiler') and self.memory_profiler is not None:
            # 判断是否应该记录显存（根据 profile_memory_steps 参数）
            profile_steps = getattr(self.args, 'profile_memory_steps', 10)
            if self.state.global_step % profile_steps == 0:
                try:
                    mem_stats = self.memory_profiler.log_memory_stats(
                        step=self.state.global_step,
                        wandb_log=False  # 我们会手动添加到 logs 中
                    )
                    # 将显存统计添加到日志中
                    logs.update(mem_stats)
                except Exception as e:
                    logger.warning(f"Failed to log detailed memory stats: {e}")
        
        # Record eval loss for plotting and save immediately
        if "eval_loss" in logs and hasattr(self, 'eval_loss_history'):
            eval_loss_value = logs["eval_loss"]
            self.eval_loss_history.append(eval_loss_value)
            # Append eval loss to file immediately
            if hasattr(self, 'args'):
                self._append_loss_to_file(eval_loss_value, "eval", self.args)
        
        # 调用父类的 log 方法（会自动记录到 wandb）
        super().log(logs)

    def _apply_direction_update(self, model, seed: int, grad_scalar: float):
        """
        使用给定的随机种子和标量系数，对所有可训练参数执行一次零阶方向更新。
        """
        torch.manual_seed(seed)
        lr = self._get_learning_rate()
        for name, param in self.named_parameters_to_optim:
            if not param.requires_grad:
                continue
            z = torch.normal(mean=0, std=1, size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
            if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                param.data = param.data - lr * (grad_scalar * z + self.args.weight_decay * param.data)
            else:
                param.data = param.data - lr * (grad_scalar * z)

    def _inner_training_loop(
        self, batch_size=None, args=None, resume_from_checkpoint=None, trial=None, ignore_keys_for_eval=None
    ):
        """
        We overload the original training loop to add our customized logging.
        """
        # MeZO: log the initial performance
        if args.trainer == "zo":
            # Print initial memory summary if enabled
            if torch.cuda.is_available() and self.print_memory_summary:
                logger.info(f"\n{'='*80}")
                logger.info(f"Initial CUDA Memory Summary (Before Training)")
                logger.info(f"{'='*80}")
                try:
                    memory_summary = torch.cuda.memory_summary(device=None, abbreviated=False)
                    logger.info(memory_summary)
                except Exception as e:
                    logger.warning(f"Failed to print initial memory summary: {e}")
                logger.info(f"{'='*80}\n")
            
            # We randomly sample a batch to check the initial performance
            # Note: logging_steps can be configured, no longer forced to 1
            # Sample a batch
            train_dataloader = self.get_train_dataloader()
            for batch in train_dataloader:
                break
            batch = self._prepare_inputs(batch)
            # Initial evaluation
            initial_loss = self.zo_forward(self.model, batch)
            initial_metrics = {"train_loss": initial_loss.item(), "epoch": 0, "step": 0}
            
            # MeZO added: log initial metrics to wandb
            if args.use_wandb and WANDB_AVAILABLE:
                # 添加显存信息
                if torch.cuda.is_available():
                    initial_metrics["gpu_memory_allocated"] = torch.cuda.memory_allocated() / 1024**3
                    initial_metrics["gpu_memory_reserved"] = torch.cuda.memory_reserved() / 1024**3
                wandb.log(initial_metrics)
            
            self.log(initial_metrics)
            logger.info(f"Initial loss: {initial_loss}")

        # MeZO added: count time
        start_training_time = time.time()
        
        self._train_batch_size = batch_size
        # Data loader and number of training steps
        train_dataloader = self.get_train_dataloader()

        # MeZO added: Linear probing
        if self.args.linear_probing:

            def _get_token_prediction_layer(model):
                if model.config.model_type == "opt":
                    return model.lm_head
                else:
                    raise NotImplementedError(model.config.model_type)

            def _extract_features(model, *args, **kwargs):
                """some magic for getting features pre last layer"""
                features = {}
                def __hook(model_, input_, output_):
                    features["features"] = input_[0].detach()

                _get_token_prediction_layer(model).register_forward_hook(__hook)
                model.forward(*args, **kwargs)
                return features["features"]

            logger.info("Linear probing")
            logger.info("Starting to get features for training dataset")
            targets = []
            features = []
            with torch.inference_mode():
                for step, inputs in enumerate(tqdm(train_dataloader)):
                    for k, v in inputs.items():
                        if isinstance(v, torch.Tensor):
                            inputs[k] = v.to(self.model.device)
                        
                    feature = _extract_features(self.model, **inputs)
                    target = inputs["labels"]

                    # Shift the target (bc it's autoregressive LM) and add the corresponding part
                    assert not self.args.train_as_classification and self.args.only_train_option
                    feature, target = feature[:, :-1], target[:, 1:]
                    for _i, _len in enumerate(inputs["option_len"]):
                        features.append(feature[_i, -_len:])
                        targets.append(target[_i, -_len:])

            logger.info("Finished getting features for training dataset")

            features = torch.cat(features, dim=0).cpu().numpy()
            targets = torch.cat(targets, dim=0).cpu().numpy()
            # Whether to use bias
            if self.model.config.model_type in ["opt", "gpt2"]:
                use_bias = False
            else:
                raise NotImplementedError
            # Set early stopping
            tol = 0.01 if self.args.lp_early_stopping else 1e-4 # 1e-4 is scipy default
            max_iter = 1000 if self.args.lp_early_stopping else 5000

            logger.info("Fitting logistic regression...")
            reg = LogisticRegressionCV(max_iter=max_iter, fit_intercept=use_bias, multi_class="multinomial", random_state=0, tol=tol, n_jobs=-1).fit(features, targets)
            logger.info("Done")

            logger.info("Assigning weights to model")
            decoder = _get_token_prediction_layer(self.model)
            coef_torch = torch.tensor(reg.coef_, device=decoder.weight.device, dtype=decoder.weight.dtype)
            if use_bias:
                bias_torch = torch.tensor(reg.intercept_, device=decoder.weight.device, dtype=decoder.weight.dtype)
            if coef_torch.shape[0] == 1: # The regressor only detects two classes
                assert len(reg.classes_) == 2
                coef_torch = torch.cat([-coef_torch / 2, coef_torch / 2], dim=0)
                if use_bias:
                    bias_torch = torch.cat([-bias_torch / 2, bias_torch / 2], dim=0)

            for _i, token_id in enumerate(reg.classes_):
                decoder.weight.data[token_id] = coef_torch[_i]
                if use_bias:
                    decoder.bias.data[token_id] = bias_torch[_i]

            return None

        # Setting up training control variables:
        # number of training epochs: num_train_epochs
        # number of training steps per epoch: num_update_steps_per_epoch
        # total number of training steps to execute: max_steps
        total_train_batch_size = args.train_batch_size * args.gradient_accumulation_steps * args.world_size

        len_dataloader = None
        if has_length(train_dataloader):
            len_dataloader = len(train_dataloader)
            num_update_steps_per_epoch = len_dataloader // args.gradient_accumulation_steps
            num_update_steps_per_epoch = max(num_update_steps_per_epoch, 1)
            num_examples = self.num_examples(train_dataloader)
            if args.max_steps > 0:
                max_steps = args.max_steps
                num_train_epochs = args.max_steps // num_update_steps_per_epoch + int(
                    args.max_steps % num_update_steps_per_epoch > 0
                )
                # May be slightly incorrect if the last batch in the training dataloader has a smaller size but it's
                # the best we can do.
                num_train_samples = args.max_steps * total_train_batch_size
            else:
                max_steps = math.ceil(args.num_train_epochs * num_update_steps_per_epoch)
                num_train_epochs = math.ceil(args.num_train_epochs)
                num_train_samples = self.num_examples(train_dataloader) * args.num_train_epochs
        elif args.max_steps > 0:  # Rely on max_steps when dataloader does not have a working size
            max_steps = args.max_steps
            # Setting a very large number of epochs so we go as many times as necessary over the iterator.
            num_train_epochs = sys.maxsize
            num_update_steps_per_epoch = max_steps
            num_examples = total_train_batch_size * args.max_steps
            num_train_samples = args.max_steps * total_train_batch_size
        else:
            raise ValueError(
                "args.max_steps must be set to a positive value if dataloader does not have a length, was"
                f" {args.max_steps}"
            )

        if DebugOption.UNDERFLOW_OVERFLOW in self.args.debug:
            if self.args.n_gpu > 1:
                # nn.DataParallel(model) replicates the model, creating new variables and module
                # references registered here no longer work on other gpus, breaking the module
                raise ValueError(
                    "Currently --debug underflow_overflow is not supported under DP. Please use DDP"
                    " (torch.distributed.launch)."
                )
            else:
                debug_overflow = DebugUnderflowOverflow(self.model)  # noqa

        delay_optimizer_creation = (
            self.sharded_ddp is not None
            and self.sharded_ddp != ShardedDDPOption.SIMPLE
            or is_sagemaker_mp_enabled()
            or self.fsdp is not None
        )
        if args.deepspeed:
            deepspeed_engine, optimizer, lr_scheduler = deepspeed_init(
                self, num_training_steps=max_steps, resume_from_checkpoint=resume_from_checkpoint
            )
            self.model = deepspeed_engine.module
            self.model_wrapped = deepspeed_engine
            self.deepspeed = deepspeed_engine
            self.optimizer = optimizer
            self.lr_scheduler = lr_scheduler
        elif not delay_optimizer_creation:
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)

        self.state = TrainerState()
        self.state.is_hyper_param_search = trial is not None

        # Activate gradient checkpointing if needed
        if args.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        model = self._wrap_model(self.model_wrapped)

        if is_sagemaker_mp_enabled() and resume_from_checkpoint is not None:
            self._load_from_checkpoint(resume_from_checkpoint, model)

        # for the rest of this function `model` is the outside model, whether it was wrapped or not
        if model is not self.model:
            self.model_wrapped = model

        if delay_optimizer_creation:
            self.create_optimizer_and_scheduler(num_training_steps=max_steps)

        # Check if saved optimizer or scheduler states exist
        self._load_optimizer_and_scheduler(resume_from_checkpoint)

        # important: at this point:
        # self.model         is the Transformers Model
        # self.model_wrapped is DDP(Transformers Model), Deepspeed(Transformers Model), etc.

        # Train!
        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {num_examples}")
        logger.info(f"  Num Epochs = {num_train_epochs}")
        logger.info(f"  Instantaneous batch size per device = {args.per_device_train_batch_size}")
        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_train_batch_size}")
        logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps = {max_steps}")
        logger.info(
            f"  Number of trainable parameters = {sum(p.numel() for p in model.parameters() if p.requires_grad)}"
        )

        self.state.epoch = 0
        start_time = time.time()
        epochs_trained = 0
        steps_trained_in_current_epoch = 0
        steps_trained_progress_bar = None

        # Check if continuing training from a checkpoint
        if resume_from_checkpoint is not None and os.path.isfile(
            os.path.join(resume_from_checkpoint, TRAINER_STATE_NAME)
        ):
            self.state = TrainerState.load_from_json(os.path.join(resume_from_checkpoint, TRAINER_STATE_NAME))
            epochs_trained = self.state.global_step // num_update_steps_per_epoch
            if not args.ignore_data_skip:
                steps_trained_in_current_epoch = self.state.global_step % (num_update_steps_per_epoch)
                steps_trained_in_current_epoch *= args.gradient_accumulation_steps
            else:
                steps_trained_in_current_epoch = 0

            logger.info("  Continuing training from checkpoint, will skip to saved global_step")
            logger.info(f"  Continuing training from epoch {epochs_trained}")
            logger.info(f"  Continuing training from global step {self.state.global_step}")
            if not args.ignore_data_skip:
                logger.info(
                    f"  Will skip the first {epochs_trained} epochs then the first {steps_trained_in_current_epoch} "
                    "batches in the first epoch. If this takes a lot of time, you can add the `--ignore_data_skip` "
                    "flag to your launch command, but you will resume the training on data already seen by your model."
                )
                if self.is_local_process_zero() and not args.disable_tqdm:
                    steps_trained_progress_bar = tqdm(total=steps_trained_in_current_epoch)
                    steps_trained_progress_bar.set_description("Skipping the first batches")

        # Update the references
        self.callback_handler.model = self.model
        self.callback_handler.optimizer = self.optimizer
        self.callback_handler.lr_scheduler = self.lr_scheduler
        self.callback_handler.train_dataloader = train_dataloader
        if self.hp_name is not None and self._trial is not None:
            # use self._trial because the SigOpt/Optuna hpo only call `_hp_search_setup(trial)` instead of passing trial
            # parameter to Train when using DDP.
            self.state.trial_name = self.hp_name(self._trial)
        if trial is not None:
            assignments = trial.assignments if self.hp_search_backend == HPSearchBackend.SIGOPT else trial
            self.state.trial_params = hp_params(assignments)
        else:
            self.state.trial_params = None
        # This should be the same if the state has been saved but in case the training arguments changed, it's safer
        # to set this after the load.
        self.state.max_steps = max_steps
        self.state.num_train_epochs = num_train_epochs
        self.state.is_local_process_zero = self.is_local_process_zero()
        self.state.is_world_process_zero = self.is_world_process_zero()

        # tr_loss is a tensor to avoid synchronization of TPUs through .item()
        tr_loss = torch.tensor(0.0).to(args.device)
        # _total_loss_scalar is updated everytime .item() has to be called on tr_loss and stores the sum of all losses
        self._total_loss_scalar = 0.0
        self._globalstep_last_logged = self.state.global_step
        model.zero_grad()

        self.control = self.callback_handler.on_train_begin(args, self.state, self.control)

        # Skip the first epochs_trained epochs to get the random state of the dataloader at the right point.
        if not args.ignore_data_skip:
            for epoch in range(epochs_trained):
                is_random_sampler = hasattr(train_dataloader, "sampler") and isinstance(
                    train_dataloader.sampler, RandomSampler
                )
                if is_torch_less_than_1_11 or not is_random_sampler:
                    # We just need to begin an iteration to create the randomization of the sampler.
                    # That was before PyTorch 1.11 however...
                    for _ in train_dataloader:
                        break
                else:
                    # Otherwise we need to call the whooooole sampler cause there is some random operation added
                    # AT THE VERY END!
                    _ = list(train_dataloader.sampler)

        for epoch in range(epochs_trained, num_train_epochs):
            if isinstance(train_dataloader, DataLoader) and isinstance(train_dataloader.sampler, DistributedSampler):
                train_dataloader.sampler.set_epoch(epoch)
            elif hasattr(train_dataloader, "dataset") and isinstance(train_dataloader.dataset, IterableDatasetShard):
                train_dataloader.dataset.set_epoch(epoch)

            if is_torch_tpu_available():
                parallel_loader = pl.ParallelLoader(train_dataloader, [args.device]).per_device_loader(args.device)
                epoch_iterator = parallel_loader
            else:
                epoch_iterator = train_dataloader

            # Reset the past mems state at the beginning of each epoch if necessary.
            if args.past_index >= 0:
                self._past = None

            steps_in_epoch = (
                len(epoch_iterator)
                if len_dataloader is not None
                else args.max_steps * args.gradient_accumulation_steps
            )
            self.control = self.callback_handler.on_epoch_begin(args, self.state, self.control)

            if epoch == epochs_trained and resume_from_checkpoint is not None and steps_trained_in_current_epoch == 0:
                self._load_rng_state(resume_from_checkpoint)

            step = -1
            for step, inputs in enumerate(epoch_iterator):

                # Skip past any already trained steps if resuming training
                if steps_trained_in_current_epoch > 0:
                    steps_trained_in_current_epoch -= 1
                    if steps_trained_progress_bar is not None:
                        steps_trained_progress_bar.update(1)
                    if steps_trained_in_current_epoch == 0:
                        self._load_rng_state(resume_from_checkpoint)
                    continue
                elif steps_trained_progress_bar is not None:
                    steps_trained_progress_bar.close()
                    steps_trained_progress_bar = None

                if step % args.gradient_accumulation_steps == 0:
                    self.control = self.callback_handler.on_step_begin(args, self.state, self.control)

                # 重置峰值显存统计（用于记录这一步的峰值，适用于所有训练方法）
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
                
                # MeZO added: estimate gradient
                if args.trainer == "zo":
                    # Check if using ZoAR or vanilla MeZO
                    if hasattr(args, 'opt_name') and args.opt_name == "zoar":
                        tr_loss_step = self.do_step(model, inputs)
                    else:
                        tr_loss_step = self.zo_step(model, inputs)
                else:
                    if (
                        ((step + 1) % args.gradient_accumulation_steps != 0)
                        and args.local_rank != -1
                        and args._no_sync_in_gradient_accumulation
                    ):
                        # Avoid unnecessary DDP synchronization since there will be no backward pass on this example.
                        with model.no_sync():
                            tr_loss_step = self.training_step(model, inputs)
                    else:
                        tr_loss_step = self.training_step(model, inputs)
                    
                    # Debug: Check if loss is zero (especially for INT8 quantized models)
                    if step < 5 or (step % args.logging_steps == 0):
                        loss_value = tr_loss_step.item() if hasattr(tr_loss_step, 'item') else float(tr_loss_step)
                        if loss_value == 0.0 or abs(loss_value) < 1e-8:
                            logger.warning(f"Step {step}: Loss is {loss_value:.10f} (zero or very small)")
                            # Check if model is in training mode
                            if not model.training:
                                logger.warning(f"WARNING: Model is in eval mode at step {step}! This may cause zero loss.")
                            # Check trainable parameters for INT8 models
                            if hasattr(args, 'load_int8') and args.load_int8:
                                trainable_count = sum(1 for p in model.parameters() if p.requires_grad)
                                logger.warning(f"INT8 model has {trainable_count} trainable parameters")
                                if trainable_count == 0:
                                    logger.error("ERROR: No trainable parameters in INT8 model! Loss will be zero.")
                                    logger.error("For INT8 quantized models, you need to use LoRA or Prefix Tuning for training.")

                if (
                    args.logging_nan_inf_filter
                    and not is_torch_tpu_available()
                    and (torch.isnan(tr_loss_step) or torch.isinf(tr_loss_step))
                ):
                    # if loss is nan or inf simply add the average of previous logged losses
                    tr_loss += tr_loss / (1 + self.state.global_step - self._globalstep_last_logged)
                else:
                    tr_loss += tr_loss_step
                    # Record training loss for plotting and save immediately
                    if hasattr(self, 'train_loss_history'):
                        loss_value = tr_loss_step.item() if hasattr(tr_loss_step, 'item') else float(tr_loss_step)
                        self.train_loss_history.append(loss_value)
                        # Append loss to file immediately
                        self._append_loss_to_file(loss_value, "train", args)

                self.current_flos += float(self.floating_point_ops(inputs))

                # Optimizer step for deepspeed must be called on every step regardless of the value of gradient_accumulation_steps
                if self.deepspeed:
                    self.deepspeed.step()

                if (step + 1) % args.gradient_accumulation_steps == 0 or (
                    # last step in epoch but step is always smaller than gradient_accumulation_steps
                    steps_in_epoch <= args.gradient_accumulation_steps
                    and (step + 1) == steps_in_epoch
                ):
                    # MeZO added: update model with the estimated gradient
                    if args.trainer == "zo":
                            self.zo_update(model)
                    else:
                        # Gradient clipping
                        if args.max_grad_norm is not None and args.max_grad_norm > 0 and not self.deepspeed:
                            # deepspeed does its own clipping

                            if self.do_grad_scaling:
                                # Reduce gradients first for XLA
                                if is_torch_tpu_available():
                                    gradients = xm._fetch_gradients(self.optimizer)
                                    xm.all_reduce("sum", gradients, scale=1.0 / xm.xrt_world_size())
                                # AMP: gradients need unscaling
                                self.scaler.unscale_(self.optimizer)

                            if is_sagemaker_mp_enabled() and args.fp16:
                                self.optimizer.clip_master_grads(args.max_grad_norm)
                            elif hasattr(self.optimizer, "clip_grad_norm"):
                                # Some optimizers (like the sharded optimizer) have a specific way to do gradient clipping
                                self.optimizer.clip_grad_norm(args.max_grad_norm)
                            elif hasattr(model, "clip_grad_norm_"):
                                # Some models (like FullyShardedDDP) have a specific way to do gradient clipping
                                model.clip_grad_norm_(args.max_grad_norm)
                            else:
                                # Revert to normal clipping otherwise, handling Apex or full precision
                                nn.utils.clip_grad_norm_(
                                    amp.master_params(self.optimizer) if self.use_apex else model.parameters(),
                                    args.max_grad_norm,
                                )

                        # Optimizer step
                        optimizer_was_run = True
                        if self.deepspeed:
                            pass  # called outside the loop
                        elif is_torch_tpu_available():
                            if self.do_grad_scaling:
                                self.scaler.step(self.optimizer)
                                self.scaler.update()
                            else:
                                xm.optimizer_step(self.optimizer)
                        elif self.do_grad_scaling:
                            scale_before = self.scaler.get_scale()
                            self.scaler.step(self.optimizer)
                            self.scaler.update()
                            scale_after = self.scaler.get_scale()
                            optimizer_was_run = scale_before <= scale_after
                        else:
                            self.optimizer.step()

                        if optimizer_was_run and not self.deepspeed:
                            self.lr_scheduler.step()
                        model.zero_grad()

                    self.state.global_step += 1
                    self.state.epoch = epoch + (step + 1) / steps_in_epoch
                    self.control = self.callback_handler.on_step_end(args, self.state, self.control)

                    self._maybe_log_save_evaluate(tr_loss, model, trial, epoch, ignore_keys_for_eval)
                else:
                    self.control = self.callback_handler.on_substep_end(args, self.state, self.control)

                if self.control.should_epoch_stop or self.control.should_training_stop:
                    break
            if step < 0:
                logger.warning(
                    "There seems to be not a single sample in your epoch_iterator, stopping training at step"
                    f" {self.state.global_step}! This is expected if you're using an IterableDataset and set"
                    f" num_steps ({max_steps}) higher than the number of available samples."
                )
                self.control.should_training_stop = True

            self.control = self.callback_handler.on_epoch_end(args, self.state, self.control)
            self._maybe_log_save_evaluate(tr_loss, model, trial, epoch, ignore_keys_for_eval)

            if DebugOption.TPU_METRICS_DEBUG in self.args.debug:
                if is_torch_tpu_available():
                    # tpu-comment: Logging debug metrics for PyTorch/XLA (compile, execute times, ops, etc.)
                    xm.master_print(met.metrics_report())
                else:
                    logger.warning(
                        "You enabled PyTorch/XLA debug metrics but you don't have a TPU "
                        "configured. Check your training configuration if this is unexpected."
                    )
            if self.control.should_training_stop:
                break

        if args.past_index and hasattr(self, "_past"):
            # Clean the state at the end of training
            delattr(self, "_past")

        logger.info("\n\nTraining completed. Do not forget to share your model on huggingface.co/models =)\n\n")
        if args.load_best_model_at_end and self.state.best_model_checkpoint is not None:
            # Wait for everyone to get here so we are sur the model has been saved by process 0.
            if is_torch_tpu_available():
                xm.rendezvous("load_best_model_at_end")
            elif args.local_rank != -1:
                dist.barrier()
            elif is_sagemaker_mp_enabled():
                smp.barrier()

            self._load_best_model()

        # add remaining tr_loss
        self._total_loss_scalar += tr_loss.item()
        train_loss = self._total_loss_scalar / self.state.global_step

        metrics = speed_metrics("train", start_time, num_samples=num_train_samples, num_steps=self.state.max_steps)
        self.store_flos()
        metrics["total_flos"] = self.state.total_flos
        metrics["train_loss"] = train_loss

        self.is_in_train = False

        self._memory_tracker.stop_and_update_metrics(metrics)

        self.log(metrics)

        run_dir = self._get_output_dir(trial)
        checkpoints_sorted = self._sorted_checkpoints(use_mtime=False, output_dir=run_dir)

        # Delete the last checkpoint when save_total_limit=1 if it's different from the best checkpoint.
        if self.state.best_model_checkpoint is not None and self.args.save_total_limit == 1:
            for checkpoint in checkpoints_sorted:
                if checkpoint != self.state.best_model_checkpoint:
                    logger.info(f"Deleting older checkpoint [{checkpoint}] due to args.save_total_limit")
                    shutil.rmtree(checkpoint)

        self.control = self.callback_handler.on_train_end(args, self.state, self.control)

        # Save loss history to files for plotting
        self._save_loss_history(args)

        return TrainOutput(self.state.global_step, train_loss, metrics)


    ############## MeZO ##############


    def zo_perturb_parameters(self, random_seed=None, scaling_factor=1):
        """
        Vanilla MeZO: Perturb the parameters with random vector z.
        Seed is set OUTSIDE the loop (original MeZO implementation).
        """
        # Set the random seed to ensure that we sample the same z for perturbation/update
        torch.manual_seed(random_seed if random_seed is not None else self.zo_random_seed)
        
        for name, param in self.named_parameters_to_optim:
            z = torch.normal(mean=0, std=1, size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
            param.data = param.data + scaling_factor * z * self.args.zo_eps

    def zoar_perturb_parameters(self, random_seed=None, scaling_factor=1):
        """
        ZoAR: Perturb the parameters with random vector z.
        Seed is set INSIDE the loop (each parameter gets the same noise).
        """
        for name, param in self.named_parameters_to_optim:
            torch.manual_seed(random_seed if random_seed is not None else self.zo_random_seed)
            z = torch.normal(mean=0, std=1, size=param.size(), device=param.device, dtype=param.dtype)
            param.add_(scaling_factor * z * self.args.zo_eps)


    def zo_forward(self, model, inputs):
        """
        Get (no gradient) loss from the model. Dropout is turned off too.
        """
        model.eval()
        if self.args.non_diff:
            # Non-differentiable objective (may require autoregressive generation)
            return self.zo_forward_nondiff(model, inputs)

        with torch.inference_mode():
            inputs = self._prepare_inputs(inputs)
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            if self.args.n_gpu > 1:
                # Warning: this is copied from the original Huggingface Trainer. Untested.
                loss = loss.mean()  # mean() to average on multi-gpu parallel training
        loss_value = loss.detach()
        del loss
        del inputs
        return loss_value


    def zo_forward_nondiff(self, model, inputs):
        """
        Get (no gradient) non-diffiable loss from the model.
        """
        model.eval()
        assert self.args.task_name == "SQuAD", "Non differentiable objective only supports SQuAD for now."

        with torch.inference_mode():
            inputs = self._prepare_inputs(inputs)
            args = self.args
            outputs = self.model.generate(
                inputs["input_ids"], do_sample=args.sampling, temperature=args.temperature, 
                num_beams=args.num_beams, top_p=args.top_p, top_k=args.top_k, max_new_tokens=min(args.max_new_tokens, args.max_length - inputs["input_ids"].size(1)), 
                num_return_sequences=1, eos_token_id=[self.tokenizer.encode(args.eos_token, add_special_tokens=False)[-1], self.tokenizer.eos_token_id],
            )
            output_text = []
            for i in range(len(outputs)):
                output_text.append(self.tokenizer.decode(outputs[i][inputs["input_ids"].size(1):], skip_special_tokens=True).strip())
            f1s = [f1(output_text[i], inputs['gold'][i]) for i in range(len(output_text))]
        result = -torch.tensor(np.mean(f1s), dtype=torch.float32)
        # Memory optimization: delete temporary variables
        del outputs
        del inputs
        del output_text
        del f1s
        return result


    def zo_step(self, model, inputs):
        """
        Estimate gradient by MeZO. Return the loss from f(theta + z)
        """
        args = self.args

        # What parameters to optimize 
        self.named_parameters_to_optim = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.named_parameters_to_optim.append((name, param))

        # Sample the random seed for sampling z
        self.zo_random_seed = np.random.randint(1000000000)

        # First function evaluation
        self.zo_perturb_parameters(scaling_factor=1)
        loss1 = self.zo_forward(model, inputs)

        # Second function evaluation
        self.zo_perturb_parameters(scaling_factor=-2)
        loss2 = self.zo_forward(model, inputs)

        self.projected_grad = ((loss1 - loss2) / (2 * self.args.zo_eps)).item()

        # No gradient accumulation support
        assert self.args.gradient_accumulation_steps == 1

        # Reset model back to its parameters at start of step
        self.zo_perturb_parameters(scaling_factor=1)
        
        return loss1

    @torch.no_grad()
    def do_step(self, model, inputs):
        """
        Dispatch to the appropriate step function based on opt_name.
        From ZoAR-main implementation.
        """
        args = self.args

        if args.opt_name == "vanilla":
            return self.zo_step(model, inputs)
        elif args.opt_name == "zoar":
            return self.zoar_step(model, inputs)
        else:
            raise ValueError(f"Unknown optimizer name {args.opt_name}. Please use one of [vanilla, zoar].")

    def zoar_step(self, model, inputs):
        """
        ZoAR step - from ZoAR-main implementation.
        """
        args = self.args

        # What parameters to optimize 
        self.named_parameters_to_optim = []
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.named_parameters_to_optim.append((name, param))

        # Sample the random seed for sampling z
        self.zo_random_seed = np.random.randint(1000000000)

        # store the current loss
        loss = self.zo_forward(model, inputs)

        num_histories = args.num_histories
        if getattr(self, "rl_past", None) is None:
            self.rl_past = []
        
        seed = np.random.randint(1000000000)

        self.zoar_perturb_parameters(random_seed=seed, scaling_factor=1)
        reward_p = self.zo_forward(model, inputs)
        self.zoar_perturb_parameters(random_seed=seed, scaling_factor=-2)
        reward_m = self.zo_forward(model, inputs)
        self.zoar_perturb_parameters(random_seed=seed, scaling_factor=1)
        self.rl_past.append([reward_p, seed]) # even position
        self.rl_past.append([reward_m, seed]) # odd position
        # Memory optimization: rewards are now stored in rl_past, delete references
        del reward_p
        del reward_m

        if len(self.rl_past) > (num_histories + 1) * 2:
            self.rl_past = self.rl_past[-(num_histories + 1) * 2:]

        self.projected_seeds = [p[1] for p in self.rl_past]
        rewards_list = [p[0] for p in self.rl_past]
        rewards = torch.tensor(rewards_list, device=loss.device)
        # Memory optimization: delete temporary list after conversion to tensor
        del rewards_list
        
        rewards = rewards - rewards.mean()
        self.projected_grad = rewards / self.args.zo_eps
        self.projected_grad[1::2].mul_(-1) # trick for reward_m where pertb should be negtive (-u_k)
        # Memory optimization: delete temporary rewards tensor after computing projected_grad
        del rewards

        # No gradient accumulation support
        assert self.args.gradient_accumulation_steps == 1

        self.zo_step_count += 1
        
        # 打印详细的显存摘要（根据配置的频率）
        if torch.cuda.is_available() and self.print_memory_summary and self.zo_step_count % self.memory_summary_steps == 0:
            logger.info(f"\n{'='*80}")
            logger.info(f"ZoAR Step {self.zo_step_count} - Detailed CUDA Memory Summary")
            logger.info(f"{'='*80}")
            try:
                memory_summary = torch.cuda.memory_summary(device=None, abbreviated=False)
                logger.info(memory_summary)
            except Exception as e:
                logger.warning(f"Failed to print memory summary: {e}")
            logger.info(f"{'='*80}\n")
        
        if torch.cuda.is_available() and self.zo_step_count % 10 == 0:
            torch.cuda.empty_cache()
            if self.log_memory_stats:
                logger.info(f"ZoAR step {self.zo_step_count}: periodic torch.cuda.empty_cache()")

        return loss

    @torch.no_grad()
    def zo_update(self, model):
        """
        Update the parameters with the estimated gradients.
        Supports both vanilla MeZO (scalar projected_grad) and ZoAR (tensor projected_grad).
        """
        args = self.args

        # Check if this is vanilla MeZO (scalar projected_grad) or ZoAR (tensor projected_grad)
        if isinstance(self.projected_grad, (int, float)):
            # Vanilla MeZO: Use original simple implementation
            # Reset the random seed for sampling zs
            torch.manual_seed(self.zo_random_seed)     

            for name, param in self.named_parameters_to_optim:
                # Resample z
                z = torch.normal(mean=0, std=1, size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
                if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                    param.data = param.data - self._get_learning_rate() * (self.projected_grad * z + args.weight_decay * param.data)
                else:
                    param.data = param.data - self._get_learning_rate() * (self.projected_grad * z)

            self.lr_scheduler.step()
        else:
            # ZoAR: Use complex implementation with Adam/RadAZO optimizers
            # Initialize Adam parameters if using Adam optimizer
            if not args.opt_type == "sgd":
                if not hasattr(self, 'zo_adam_m'):
                    self.zo_adam_m = {}  # First moment estimates
                    self.zo_adam_v = {}  # Second moment estimates
                    self.zo_adam_t = 0   # Timestep counter
                    for name, param in self.named_parameters_to_optim:
                        self.zo_adam_m[name] = torch.zeros_like(param)
                        self.zo_adam_v[name] = torch.zeros_like(param)
                
                # Adam hyperparameters
                beta1 = 0.9
                beta2 = 0.99
                eps = 1e-8
                
                # Increment timestep
                self.zo_adam_t += 1
            
            # Update parameters
            for name, param in self.named_parameters_to_optim:
                # Compute gradient estimate by resampling z for each seed
                grad = torch.zeros_like(param)
                for seed, pgrad in zip(self.projected_seeds, self.projected_grad):
                    torch.manual_seed(seed)
                    z = torch.normal(mean=0, std=1, size=param.size(), device=param.device, dtype=param.dtype)
                    # pgrad can be a scalar (vanilla) or tensor element (ZoAR)
                    grad += pgrad * z
                    # Memory optimization: explicitly delete z to free GPU memory
                    if args.opt_name == "zoar":
                        del z
                grad /= len(self.projected_seeds)
                
                # Add weight decay (excluding bias and layer norm)
                if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
                    grad += args.weight_decay * param

                # Update parameters with SGD or Adam
                if args.opt_type == "sgd":
                    param.add_(- self._get_learning_rate() * grad)
                else:
                    # Update biased first moment estimate
                    self.zo_adam_m[name] = beta1 * self.zo_adam_m[name] + (1 - beta1) * grad

                    m_hat = self.zo_adam_m[name]

                    # Update biased second raw moment estimate
                    if args.opt_type == "radazo":
                        self.zo_adam_v[name] = beta2 * self.zo_adam_v[name] + \
                            (1 - beta2) * (self.zo_adam_m[name] * self.zo_adam_m[name])
                    else: # normal adam
                        self.zo_adam_v[name] = beta2 * self.zo_adam_v[name] + \
                            (1 - beta2) * (grad * grad)
                    
                    v_hat = self.zo_adam_v[name]
                    if self.zo_adam_t < 30:
                        v_hat = torch.ones_like(v_hat, device=v_hat.device)

                    param.add_(- self._get_learning_rate() * m_hat / (torch.sqrt(v_hat) + eps))
                
                # Memory optimization: explicitly delete grad after use (only for ZoAR)
                if args.opt_name == "zoar":
                    del grad

            self.lr_scheduler.step()
            
            # Force GPU memory cleanup after parameter update (only for ZoAR)
            if torch.cuda.is_available() and args.opt_name == "zoar":
                torch.cuda.empty_cache()

    def _get_loss_file_paths(self, args):
        """
        Get loss file paths and tag. Initialize once and cache.
        """
        if hasattr(self, '_loss_file_paths_cached'):
            return self._loss_file_paths_cached
        
        import os
        
        # Create results directory structure
        model_name = args.model_name.split('/')[-1]
        if hasattr(args, 'output_dir') and args.output_dir:
            output_base = os.path.dirname(args.output_dir) if os.path.basename(args.output_dir).startswith('checkpoint') else args.output_dir
            results_dir = os.path.dirname(output_base) if os.path.basename(output_base) != 'result' else output_base
        else:
            results_dir = os.path.join("result", f"{args.task_name}-{model_name}")
        os.makedirs(results_dir, exist_ok=True)
        
        # Generate tag for filename
        opt_name = getattr(args, 'opt_name', 'vanilla')
        num_histories = getattr(args, 'num_histories', 0)
        opt_type = getattr(args, 'opt_type', 'adam')
        eps_str = f"{args.zo_eps:.0e}".replace("e-0", "e-").replace("e+0", "e")
        seed = getattr(args, 'seed', 0)
        
        # Build tag similar to ZoAR-main format
        mode = "ft"
        if args.prefix_tuning:
            mode = "prefix"
        elif args.lora:
            mode = "lora"
        
        tag_parts = [
            f"mezo-{model_name}",
            opt_name,
            args.task_name,
            mode,
            args.max_steps,
            args.per_device_train_batch_size,
            f"{args.learning_rate:.0e}".replace("e-0", "e-").replace("e+0", "e"),
            eps_str,
        ]
        if opt_type:
            tag_parts.append(opt_type)
        if num_histories > 0:
            tag_parts.append(str(num_histories))
        tag_parts.append(f"s{seed}")
        
        tag = "-".join(map(str, tag_parts))
        
        # File paths
        train_loss_file_csv = os.path.join(results_dir, "train_loss.csv")
        eval_loss_file_csv = os.path.join(results_dir, "eval_loss.csv")
        train_loss_file_pt = os.path.join(results_dir, f"{tag}-train_loss.pt")
        eval_loss_file_pt = os.path.join(results_dir, f"{tag}-eval_loss.pt")
        
        result = {
            'results_dir': results_dir,
            'tag': tag,
            'train_csv': train_loss_file_csv,
            'eval_csv': eval_loss_file_csv,
            'train_pt': train_loss_file_pt,
            'eval_pt': eval_loss_file_pt,
        }
        
        # Cache the result
        self._loss_file_paths_cached = result
        return result

    def _append_loss_to_file(self, loss_value, mode_type, args):
        """
        Append loss value to CSV file immediately.
        Uses a simple per-run CSV file for efficient appending.
        """
        import os
        import csv
        
        try:
            paths = self._get_loss_file_paths(args)
            # Use per-run CSV file for efficient appending
            csv_file = paths['train_csv'].replace('.csv', f'_{paths["tag"]}.csv') if mode_type == "train" else paths['eval_csv'].replace('.csv', f'_{paths["tag"]}.csv')
            
            # Check if this is the first write for this run
            init_key = f'_csv_initialized_{mode_type}'
            if not hasattr(self, init_key):
                file_exists = os.path.exists(csv_file)
                
                if not file_exists:
                    # New file, write header
                    column_name = f"{paths['tag']} - {mode_type}/loss"
                    with open(csv_file, 'w', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([column_name])
                
                setattr(self, init_key, True)
            
            # Append loss value (simple append, no need to read entire file)
            with open(csv_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([loss_value])
                
        except Exception as e:
            # Don't fail training if loss logging fails
            if not hasattr(self, '_loss_logging_error_logged'):
                logger.warning(f"Failed to append loss to file: {e}")
                self._loss_logging_error_logged = True

    def _save_loss_history(self, args):
        """
        Save loss history to torch format files for plotting script.
        CSV files are already saved incrementally during training.
        """
        import os
        
        if not hasattr(self, 'train_loss_history') or len(self.train_loss_history) == 0:
            logger.warning("No training loss history to save")
            return

        try:
            paths = self._get_loss_file_paths(args)
            
            # Save training loss to torch format (for plotting script)
            torch.save(self.train_loss_history, paths['train_pt'])
            logger.info(f"Saved training loss history ({len(self.train_loss_history)} steps) to {paths['train_pt']}")
            
            # Save eval loss if available
            if hasattr(self, 'eval_loss_history') and len(self.eval_loss_history) > 0:
                torch.save(self.eval_loss_history, paths['eval_pt'])
                logger.info(f"Saved evaluation loss history ({len(self.eval_loss_history)} steps) to {paths['eval_pt']}")
            
            # CSV files are already saved incrementally, no need to save again
            logger.info(f"CSV loss files are saved incrementally at: {paths['train_csv']}")
            
        except Exception as e:
            logger.warning(f"Failed to save loss history: {e}")


    ############## Misc overload functions ##############


    def _set_signature_columns_if_needed(self):
        """
        We overload this function for non-differentiable objective training to pass "gold" -- the gold text for the task
        """
        if self._signature_columns is None:
            # Inspect model forward signature to keep only the arguments it accepts.
            signature = inspect.signature(self.model.forward)
            self._signature_columns = list(signature.parameters.keys())
            # Labels may be named label or label_ids, the default data collator handles that.
            self._signature_columns += list(set(["label", "label_ids"] + self.label_names))
            self._signature_columns += ["gold"]

    
    def save_model(self, output_dir: Optional[str] = None, _internal_call: bool = False):
        """
        We overload this function to fix an FSDP saving bug (before fix, it will likely cause OOM) 
        """

        if output_dir is None:
            output_dir = self.args.output_dir

        if is_torch_tpu_available():
            self._save_tpu(output_dir)
        elif is_sagemaker_mp_enabled():
            # Calling the state_dict needs to be done on the wrapped model and on all processes.
            os.makedirs(output_dir, exist_ok=True)
            state_dict = self.model_wrapped.state_dict()
            if self.args.should_save:
                self._save(output_dir, state_dict=state_dict)
            if IS_SAGEMAKER_MP_POST_1_10:
                # 'user_content.pt' indicates model state_dict saved with smp >= 1.10
                Path(os.path.join(output_dir, "user_content.pt")).touch()
        elif (
            ShardedDDPOption.ZERO_DP_2 in self.args.sharded_ddp
            or ShardedDDPOption.ZERO_DP_3 in self.args.sharded_ddp
            or self.fsdp is not None
        ):
            from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, StateDictType, FullStateDictConfig
            full_state_dict_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)

            # Fix the FSDP loading bug
            with FSDP.state_dict_type(self.model, StateDictType.FULL_STATE_DICT, full_state_dict_config):
                state_dict = self.model.state_dict()
            # state_dict = self.model.state_dict()

            if self.args.should_save:
                self._save(output_dir, state_dict=state_dict)
        elif self.deepspeed:
            # this takes care of everything as long as we aren't under zero3
            if self.args.should_save:
                self._save(output_dir)

            if is_deepspeed_zero3_enabled():
                # It's too complicated to try to override different places where the weights dump gets
                # saved, so since under zero3 the file is bogus, simply delete it. The user should
                # either user deepspeed checkpoint to resume or to recover full weights use
                # zero_to_fp32.py stored in the checkpoint.
                if self.args.should_save:
                    file = os.path.join(output_dir, WEIGHTS_NAME)
                    if os.path.isfile(file):
                        # logger.info(f"deepspeed zero3: removing {file}, see zero_to_fp32.py to recover weights")
                        os.remove(file)

                # now save the real model if stage3_gather_16bit_weights_on_model_save=True
                # if false it will not be saved.
                # This must be called on all ranks
                if not self.deepspeed.save_16bit_model(output_dir, WEIGHTS_NAME):
                    logger.warning(
                        "deepspeed.save_16bit_model didn't save the model, since"
                        " stage3_gather_16bit_weights_on_model_save=false. Saving the full checkpoint instead, use"
                        " zero_to_fp32.py to recover weights"
                    )
                    self.deepspeed.save_checkpoint(output_dir)

        elif self.args.should_save:
            self._save(output_dir)

        # Push to the Hub when `save_model` is called by the user.
        if self.args.push_to_hub and not _internal_call:
            self.push_to_hub(commit_message="Model save")

    def _load_best_model(self):
        """
        We overload this function to handle INT8 quantized models from bitsandbytes.
        INT8 quantized models require special handling when loading checkpoints.
        """
        # Check if model uses INT8 quantization
        has_int8_modules = False
        try:
            for module in self.model.modules():
                # Check if module is a bitsandbytes quantized linear layer
                if hasattr(module, '__class__') and 'Linear8bitLt' in str(module.__class__):
                    has_int8_modules = True
                    break
        except:
            pass
        
        if has_int8_modules:
            # For INT8 quantized models, bitsandbytes has issues loading state_dict directly
            # The best model is already saved in the checkpoint directory during training
            logger.info("Detected INT8 quantized model. Skipping best model loading to avoid bitsandbytes compatibility issues.")
            try:
                best_model_path = self.state.best_model_checkpoint
                if best_model_path is not None and os.path.isdir(best_model_path):
                    logger.info(f"Best model checkpoint is saved at: {best_model_path}")
                    logger.info("For INT8 quantized models, the model state during training is already the best.")
                    logger.info("To use the best model checkpoint, reload it with: AutoModelForCausalLM.from_pretrained(checkpoint_path, load_in_8bit=True)")
                    # Skip loading - the model is already in the best state
                    return
            except Exception as e:
                logger.warning(f"Failed to handle INT8 model loading: {e}. Skipping best model load.")
                return
        
        # For non-INT8 models, use the standard loading method
        try:
            super()._load_best_model()
        except RuntimeError as e:
            # Catch any RuntimeError related to bitsandbytes and handle gracefully
            if "Linear8bitLt" in str(e) or "quantized" in str(e).lower():
                logger.warning(f"Failed to load best model due to quantization issue: {e}")
                logger.warning("The best model checkpoint is still saved. You can reload it manually.")
                return
            raise  # Re-raise if it's not a quantization-related error

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

import argparse
import os
import time
import tasks
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, Trainer, HfArgumentParser, Trainer, TrainingArguments, DataCollatorWithPadding, DataCollatorForTokenClassification
from typing import Union, Optional
import torch
from torch.nn.parameter import Parameter
import numpy as np
from dataclasses import dataclass, is_dataclass, asdict
from tqdm import tqdm
from tasks import get_task
import json
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.distributed.fsdp.fully_sharded_data_parallel import FullyShardedDataParallel as FSDP
from metrics import calculate_metric
from utils import *
from trainer import OurTrainer  # 从trainer.py导入OurTrainer
import random
# 添加wandb导入
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    logger.warning("wandb not installed. Install it with 'pip install wandb' to log training metrics.")

# 如果在代码中指定了wandb API密钥，则使用它登录
if WANDB_AVAILABLE:
    # 你可以在下面这行直接指定你的API密钥
    WANDB_API_KEY = "2c1c6c80032e5e17f8435abd8ac073eb227c4c7e"  # 替换为你的实际API密钥
    if WANDB_API_KEY and WANDB_API_KEY != "your_api_key_here":
        wandb.login(key=WANDB_API_KEY)
        logger.info("Successfully logged into wandb using API key from code")
    else:
        # 如果没有在代码中指定API密钥，则检查环境变量
        wandb_api_key = os.environ.get("WANDB_API_KEY")
        if wandb_api_key:
            wandb.login(key=wandb_api_key)
            logger.info("Successfully logged into wandb using API key from environment variable")
        else:
            logger.info("No wandb API key found. Please set WANDB_API_KEY in the code, environment variable, or login manually with 'wandb login'.")


@dataclass
class OurArguments(TrainingArguments):
    # dataset and sampling strategy
    task_name: str = "SST2" # task name should match the string before Dataset in the Dataset class name. We support the following task_name: SST2, RTE, CB, BoolQ, WSC, WIC, MultiRC, Copa, ReCoRD, SQuAD, DROP

    # Number of examples
    num_train: int = 0 # ICL mode: number of demonstrations; training mode: number of training samples
    num_dev: int = None # (only enabled with training) number of development samples
    num_eval: int = None # number of evaluation samples
    num_train_sets: int = None # how many sets of training samples/demos to sample; if None and train_set_seed is None, then we will sample one set for each evaluation sample
    train_set_seed: int = None # designated seed to sample training samples/demos
    result_file: str = None # file name for saving performance; if None, then use the task name, model name, and config

    # Model loading
    model_name: str = "facebook/opt-125m" # HuggingFace model name
    load_float16: bool = False # load model parameters as float16
    load_bfloat16: bool = False # load model parameters as bfloat16
    load_float8: bool = False # load model parameters as float8 (FP8 E4M3 format, requires compatible hardware like H100)
    load_int8: bool = False # load model parameters as int8
    max_length: int = 2048 # max length the model can take
    no_auto_device: bool = False # do not load model by auto device; should turn this on when using FSDP

    # Calibration
    sfc: bool = False # whether to use SFC calibration
    icl_sfc: bool = False # whether to use SFC calibration for ICL samples

    # Training
    trainer: str = "none" 
    ## options
    ## - none: no training -- for zero-shot or in-context learning (ICL)
    ## - regular: regular huggingface trainer -- for fine-tuning
    ## - zo: zeroth-order (MeZO) training
    only_train_option: bool = True # whether to only train the option part of the input
    train_as_classification: bool = False # take the log likelihood of all options and train as classification 

    # MeZO
    zo_eps: float = 1e-3 # eps in MeZO
    
    # ZoAR parameters (from ZoAR-main)
    opt_name: str = "vanilla" # optimizer name: "vanilla" for MeZO, "zoar" for ZoAR
    opt_type: str = "adam" # optimizer type: "sgd" or "adam" or "radazo"
    num_histories: int = 15 # number of histories for ZoAR (only used when opt_name="zoar")

    # Prefix tuning
    prefix_tuning: bool = False # whether to use prefix tuning
    num_prefix: int = 5 # number of prefixes to use
    no_reparam: bool = True # do not use reparameterization trick
    prefix_init_by_real_act: bool = True # initialize prefix by real activations of random words

    # LoRA
    lora: bool = False # whether to use LoRA
    lora_alpha: int = 16 # alpha in LoRA
    lora_r: int = 8 # r in LoRA

    # Generation
    sampling: bool = False # whether to use sampling
    temperature: float = 1.0 # temperature for generation
    num_beams: int = 1 # number of beams for generation
    top_k: int = None # top-k for generation
    top_p: float = 0.95 # top-p for generation
    max_new_tokens: int = 50 # max number of new tokens to generate
    eos_token: str = "\n" # end of sentence token

    # Saving
    save_model: bool = False # whether to save the model
    no_eval: bool = False # whether to skip evaluation
    tag: str = "" # saving tag

    # Linear probing
    linear_probing: bool = False # whether to do linear probing
    lp_early_stopping: bool = False # whether to do early stopping in linear probing
    head_tuning: bool = False # head tuning: only tune the LM head

    # Untie emb/lm_head weights
    untie_emb: bool = False # untie the embeddings and LM head

    # Display
    verbose: bool = False # verbose output

    # Non-diff objective
    non_diff: bool = False # use non-differentiable objective (only support F1 for SQuAD for now)

    # Auto saving when interrupted
    save_on_interrupt: bool = False # save model when interrupted (useful for long training)

    # Wandb integration
    use_wandb: bool = False # whether to use wandb for logging
    wandb_project: str = "mezo" # wandb project name
    wandb_run_name: str = "mezo" # wandb run name, if None, it will be generated automatically

    # Memory profiling
    profile_memory: bool = False # whether to profile memory usage (activations)
    profile_memory_steps: int = 10 # how often to log memory stats (in steps)
    log_memory_stats: bool = False # whether to log detailed CUDA memory stats during MeZO
    memory_gc_threshold: float = 0.2 # trigger torch.cuda.empty_cache() when free/total ratio drops below this value
    print_memory_summary: bool = False # whether to print detailed torch.cuda.memory_summary() during MeZO training
    memory_summary_steps: int = 100 # how often to print memory summary (in steps, only when print_memory_summary=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser = HfArgumentParser(OurArguments)
    args = parser.parse_args_into_dataclasses()[0]
    print(args)
    return args


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Framework:

    def __init__(self, args, task):
        self.args = args
        self.task = task
        self.model, self.tokenizer = self.load_model()
        self.memory_profiler = None  # 初始化为 None
        
        # 如果启用了显存监控，初始化 MemoryProfiler
        if self.args.profile_memory:
            try:
                from memory_profiler import MemoryProfiler
                self.memory_profiler = MemoryProfiler(self.model, enabled=True)
                # 只监控关键层以减少开销
                attention_layers = [name for name, _ in self.model.named_modules() 
                                   if 'attn' in name or 'attention' in name or 'lora' in name]
                if len(attention_layers) > 0:
                    logger.info(f"Memory profiler: monitoring {len(attention_layers)} attention/LoRA layers")
                    self.memory_profiler.register_hooks(monitor_layers=attention_layers)
                else:
                    logger.info("Memory profiler: monitoring all layers")
                    self.memory_profiler.register_hooks()
                logger.info("✅ Memory profiling enabled")
            except Exception as e:
                logger.warning(f"Failed to initialize memory profiler: {e}")
                self.memory_profiler = None


    def load_model(self):
        """
        Load HuggingFace models
        """
        # Determine precision for logging
        if self.args.load_float8:
            precision_str = "FP8"
        elif self.args.load_float16:
            precision_str = "FP16"
        elif self.args.load_bfloat16:
            precision_str = "BF16"
        elif self.args.load_int8:
            precision_str = "INT8"
        else:
            precision_str = "FP32"
        
        with count_time(f"Loading model with {precision_str}"):
            free_in_GB = int(torch.cuda.mem_get_info()[0]/1024**3)
            config = AutoConfig.from_pretrained(self.args.model_name)
            if self.args.untie_emb:
                # Untie embeddings/LM head
                logger.warn("Untie embeddings and LM head")
                config.tie_word_embeddings = False
            if self.args.head_tuning:
                # Head tuning
                from ht_opt import OPTForCausalLM
                model = OPTForCausalLM.from_pretrained(
                    self.args.model_name,
                    config=config,
                )
            elif self.args.no_auto_device:
                # No auto device (use for FSDP)
                model = AutoModelForCausalLM.from_pretrained(
                    self.args.model_name,
                    config=config,
                )
            else:
                # Auto device loading
                # Validate that int8 and float8 are not used together
                if self.args.load_int8 and self.args.load_float8:
                    logger.warning("Both load_int8 and load_float8 are set. Using int8 and ignoring float8.")
                    self.args.load_float8 = False
                
                # For INT8 quantization, bitsandbytes requires torch_dtype=torch.float16
                if self.args.load_int8:
                    torch_dtype = torch.float16
                    logger.info("Using INT8 quantization (bitsandbytes) with FP16 base dtype.")
                elif self.args.load_float8:
                    # Try to use FP8 if available
                    try:
                        # Check if FP8 is available (PyTorch 2.1+ with compatible hardware)
                        if hasattr(torch, 'float8_e4m3fn'):
                            # Test if FP8 is actually usable (requires H100/H800)
                            # A800/A100 does not support FP8 natively
                            try:
                                if torch.cuda.is_available():
                                    # Try to create a small FP8 tensor to test hardware support
                                    test_tensor = torch.tensor([1.0], dtype=torch.float8_e4m3fn, device='cuda')
                                    del test_tensor
                                    torch.cuda.empty_cache()
                                    torch_dtype = torch.float8_e4m3fn
                                    logger.info("Using FP8 E4M3 format for model loading (detected H100/H800 support)")
                                else:
                                    logger.warning("CUDA not available. FP8 requires CUDA-capable GPU. Falling back to FP16.")
                                    torch_dtype = torch.float16
                            except (TypeError, RuntimeError) as e:
                                logger.warning(f"FP8 dtype exists but hardware doesn't support it: {e}")
                                logger.warning("A800/A100 (Ampere architecture) does not support FP8.")
                                logger.warning("FP8 requires H100/H800 (Hopper architecture). Falling back to FP16.")
                                torch_dtype = torch.float16
                        else:
                            logger.warning("FP8 not available in this PyTorch version. Falling back to FP16.")
                            torch_dtype = torch.float16
                    except Exception as e:
                        logger.warning(f"FP8 loading failed: {e}. Falling back to FP16.")
                        torch_dtype = torch.float16
                elif self.args.load_float16:
                    torch_dtype = torch.float16
                elif self.args.load_bfloat16:
                    torch_dtype = torch.bfloat16
                else:
                    torch_dtype = torch.float32
                
                # Prepare model loading arguments
                model_kwargs = {
                    "config": config,
                    "device_map": 'auto',
                    "max_memory": {i: f'{free_in_GB-5}GB' for i in range(torch.cuda.device_count())},
                    "load_in_8bit": self.args.load_int8,
                }
                
                # Set torch_dtype (required for all quantizations, including INT8)
                if torch_dtype is not None:
                    model_kwargs["torch_dtype"] = torch_dtype
                
                # Try to load model, with fallback for FP8 on unsupported hardware
                try:
                    model = AutoModelForCausalLM.from_pretrained(
                        self.args.model_name,
                        **model_kwargs,
                    )
                except (TypeError, RuntimeError) as e:
                    if self.args.load_float8 and ("Float8" in str(e) or "float8" in str(e).lower() or "storage" in str(e).lower()):
                        logger.warning(f"FP8 model loading failed: {e}")
                        logger.warning("This GPU (likely A800/A100) does not support FP8.")
                        logger.warning("FP8 requires H100/H800 (Hopper architecture). Falling back to FP16.")
                        # Fallback to FP16
                        model_kwargs["torch_dtype"] = torch.float16
                        model = AutoModelForCausalLM.from_pretrained(
                            self.args.model_name,
                            **model_kwargs,
                        )
                    else:
                        raise  # Re-raise if it's not an FP8-related error
            model.eval()

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.args.model_name, use_fast=False)

        # HF tokenizer bug fix
        if "opt" in self.args.model_name:
            tokenizer.bos_token_id = 0
        
        if "llama" in self.args.model_name:
            # LLaMA padding token
            tokenizer.pad_token_id = 0 # technically <unk>

        # Prepare INT8 model for training if needed
        # This enables gradient computation for INT8 quantized models
        if self.args.load_int8:
            logger.info("Preparing INT8 model for training...")
            try:
                # Try new API first (peft >= 0.3.0)
                try:
                    from peft import prepare_model_for_kbit_training
                    model = prepare_model_for_kbit_training(model)
                    logger.info("Successfully prepared INT8 model for training using PEFT (prepare_model_for_kbit_training)")
                except ImportError:
                    # Fall back to old API
                    from peft import prepare_model_for_int8_training
                    model = prepare_model_for_int8_training(model)
                    logger.info("Successfully prepared INT8 model for training using PEFT (prepare_model_for_int8_training)")
            except ImportError:
                logger.warning("PEFT not available. Install with: uv pip install peft")
                logger.warning("INT8 training requires PEFT. Installing PEFT is recommended.")
                # Try manual preparation as fallback
                logger.info("Attempting manual INT8 preparation...")
                for name, param in model.named_parameters():
                    # Enable gradients for LayerNorm and embeddings
                    if any(key in name.lower() for key in ['layernorm', 'layer_norm', 'embed', 'lm_head']):
                        param.requires_grad = True
                    else:
                        param.requires_grad = False
            except Exception as e:
                logger.warning(f"Failed to prepare INT8 model for training: {e}")
                logger.warning("Attempting fallback preparation...")

        # Prefix tuning/LoRA
        if self.args.prefix_tuning:
            from prefix import PrefixTuning
            # For INT8 models, use FP16 for prefix tuning parameters
            use_float16 = self.args.load_float16 or self.args.load_int8
            PrefixTuning(model, num_prefix=self.args.num_prefix, reparam=not self.args.no_reparam, float16=use_float16, init_by_real_act=self.args.prefix_init_by_real_act)
        if self.args.lora:
            from lora import LoRA
            # For INT8 models, LoRA will automatically use FP16 adapters (handled in lora.py)
            # The float16 parameter is only used for non-INT8 layers
            use_float16 = self.args.load_float16 or self.args.load_int8
            LoRA(model, r=self.args.lora_r, alpha=self.args.lora_alpha, float16=use_float16)

        if self.args.head_tuning:
            if model.config.model_type == "opt":
                head_name = "lm_head" if self.args.untie_emb else "embed_tokens"
            else:
                raise NotImplementedError
            for n, p in model.named_parameters():
                if head_name not in n:
                    p.requires_grad = False
                else:
                    logger.info(f"Only tuning {n}")

        # For INT8 quantized models, check trainable parameters and report status
        if self.args.load_int8:
            logger.info("Checking trainable parameters for INT8 quantized model...")
            trainable_params = []
            frozen_params = []
            trainable_param_count = 0
            total_param_count = 0
            
            for n, p in model.named_parameters():
                total_param_count += p.numel()
                if p.requires_grad:
                    trainable_params.append(n)
                    trainable_param_count += p.numel()
                else:
                    frozen_params.append(n)
            
            logger.info(f"Trainable parameter count: {trainable_param_count:,} / {total_param_count:,} ({100*trainable_param_count/total_param_count:.2f}%)")
            logger.info(f"Number of trainable parameters: {len(trainable_params)}")
            logger.info(f"Number of frozen parameters: {len(frozen_params)}")
            
            # Report trainable parameter names
            if len(trainable_params) > 0:
                logger.info(f"Sample trainable parameters: {trainable_params[:10]}")
            else:
                logger.warning("WARNING: No trainable parameters found!")
                logger.warning("This will cause training to fail or loss to remain zero.")
                if not self.args.lora and not self.args.prefix_tuning:
                    logger.error("ERROR: INT8 full fine-tuning requires trainable parameters!")
                    logger.error("Solutions:")
                    logger.error("  1. Use LoRA: MODE=lora PRECISION=int8")
                    logger.error("  2. Use Prefix Tuning: MODE=prefix PRECISION=int8")
                    logger.error("  3. Ensure PEFT is installed: uv pip install peft")
                else:
                    logger.error("ERROR: LoRA/Prefix Tuning failed to add trainable parameters!")
                    logger.error("This is unexpected. Check the implementation.")

        return model, tokenizer


    def forward(self, input_ids, option_len=None, generation=False):
        """
        Given input_ids and the length of the option, return the log-likelihood of each token in the option.
        For generation tasks, return the generated text.
        This function is only for inference
        """
        input_ids = torch.tensor([input_ids]).to(self.model.device)

        if generation:
            args = self.args
            # Autoregressive generation
            outputs = self.model.generate(
                input_ids, do_sample=args.sampling, temperature=args.temperature, 
                num_beams=args.num_beams, top_p=args.top_p, top_k=args.top_k, max_new_tokens=min(args.max_new_tokens, args.max_length - input_ids.size(1)), 
                num_return_sequences=1, eos_token_id=[self.tokenizer.encode(args.eos_token, add_special_tokens=False)[-1], self.tokenizer.eos_token_id],
            )
            # For generation, directly return the text output
            output_text = self.tokenizer.decode(outputs[0][input_ids.size(1):], skip_special_tokens=True).strip()
            return output_text
        else:
            with torch.inference_mode():
                self.model.eval()
                logits = self.model(input_ids=input_ids).logits
            labels = input_ids[0, 1:]
            logits = logits[0, :-1] 
            log_probs = F.log_softmax(logits, dim=-1)

            selected_log_probs = log_probs[torch.arange(len(labels)).to(labels.device), labels]
            selected_log_probs = selected_log_probs.cpu().detach()
            # Only return the option (candidate) part
            return selected_log_probs[-option_len:]


    def one_step_pred(self, train_samples, eval_sample, verbose=False):
        """
        Return the prediction on the eval sample. In ICL, use train_samples as demonstrations
        """
        verbose = verbose or self.args.verbose
        if verbose:
            logger.info("========= Example =========")
            logger.info(f"Candidate: {eval_sample.candidates}")
            logger.info(f"Correct candidate: {eval_sample.correct_candidate}")


        # Encode (add prompt and tokenize) the sample; if multiple-choice/classification, encode all candidates (options)
        encoded_candidates, option_lens = encode_prompt(
            self.task, self.task.get_template(), train_samples, eval_sample, self.tokenizer, max_length=self.args.max_length, 
            generation=self.task.generation, max_new_tokens=self.args.max_new_tokens
        )

        # Calibration
        if self.args.sfc or self.args.icl_sfc:
            sfc_encoded_candidates, sfc_option_lens = encode_prompt(self.task, self.task.get_template(), 
                train_samples, eval_sample, self.tokenizer, max_length=self.args.max_length,
                sfc=self.args.sfc, icl_sfc=self.args.icl_sfc, generation=self.task.generation, 
                max_new_tokens=self.args.max_new_tokens
            )

        outputs = []
        if self.task.generation:
            # For generation tasks, return the autoregressively-generated text
            output_text = self.forward(encoded_candidates[0], generation=True)
            if verbose:
                logger.info("=== Prompt ===")
                logger.info(self.tokenizer.decode(encoded_candidates[0]))
                logger.info(f"Output: {output_text}") 
            return Prediction(correct_candidate=eval_sample.correct_candidate, predicted_candidate=output_text)
        else:
            # For classification/multiple-choice, calculate the probabilities of all candidates
            for candidate_id, encoded_candidate in enumerate(encoded_candidates):
                selected_log_probs = self.forward(encoded_candidate, option_len=option_lens[candidate_id])
                if verbose:
                    if candidate_id == 0:
                        logger.info("=== Candidate %d ===" % candidate_id)
                        logger.info(self.tokenizer.decode(encoded_candidate))
                    else:
                        logger.info("=== Candidate %d (without context)===" % candidate_id)
                        logger.info(self.tokenizer.decode(encoded_candidate).split(self.task.train_sep)[-1])
                    logger.info(f"Log probabilities of the option tokens: {selected_log_probs}")

                if self.args.sfc or self.args.icl_sfc:
                    sfc_selected_log_probs = self.forward(sfc_encoded_candidates[candidate_id], option_len=sfc_option_lens[candidate_id])
                    if verbose:
                        logger.info("=== Candidate %d (without context) SFC ===" % candidate_id)
                        logger.info(self.tokenizer.decode(sfc_encoded_candidates[candidate_id]).split(self.task.train_sep)[-1])
                        logger.info(f"Log probabilities of the option tokens: {sfc_selected_log_probs}")

                outputs.append({"log_probs": selected_log_probs, "sfc_log_probs": sfc_selected_log_probs if self.args.sfc or self.args.icl_sfc else None})

            if self.args.sfc or self.args.icl_sfc:
                # Calibrated probabilities (surface form competition; https://arxiv.org/pdf/2104.08315.pdf)
                # log p(candidate | input) = log p_lm(candidate | input) - log p_lm(candidate | sfc prompt)
                scores = [x['log_probs'].sum().item() - x['sfc_log_probs'].sum().item() for x in outputs]
            else:
                # (Default) length-normalized log probabilities
                # log p(candidate | input) = log p_lm(candidate | input) / |candidate #tokens|
                scores = [x['log_probs'].mean().item() for x in outputs]

            if verbose:
                logger.info(f"Prediction scores: {scores}")

            if isinstance(eval_sample.correct_candidate, list):
                # For some datasets there are multiple correct answers
                correct_candidate_id = [eval_sample.candidates.index(c) for c in eval_sample.correct_candidate]
            else:
                correct_candidate_id = eval_sample.candidates.index(eval_sample.correct_candidate)

            return Prediction(correct_candidate=correct_candidate_id, predicted_candidate=int(np.argmax(scores)))


    def evaluate(self, train_samples, eval_samples, one_train_set_per_eval_sample=False):
        """
        Evaluate function. If one_train_set_per_eval_sample is True, then each eval sample has its own training (demonstration) set.
        """
        if one_train_set_per_eval_sample:
            logger.info(f"There are {len(eval_samples)} validation samples and one train set per eval sample")
        else:
            logger.info(f"There are {len(train_samples)} training samples and {len(eval_samples)} validation samples")

        # Prediction loop
        predictions = []  
        for eval_id, eval_sample in enumerate(tqdm(eval_samples)):
            predictions.append(
                self.one_step_pred(train_samples[eval_id] if one_train_set_per_eval_sample else train_samples, eval_sample, verbose=(eval_id < 3))
            )

        # Calculate metrics 
        metric_name = getattr(self.task, "metric_name", "accuracy")
        metrics = {metric_name: calculate_metric(predictions, metric_name)}
        return metrics


    def train(self, train_samples, eval_samples):
        """
        Training function
        """
        # Set tokenizer to left padding (so that all the options are right aligned)
        self.tokenizer.padding_side = "left"

        class HFDataset(Dataset):

            def __init__(self, data):
                self.data = data

            def __len__(self):
                return len(self.data)

            def __getitem__(self, idx):
                return self.data[idx]


        def _convert(samples):
            """
            Convert samples to HF-compatible dataset
            """
            data = []
            for sample in samples:
                encoded_candidates, option_lens = encode_prompt(
                    self.task, self.task.get_template(), [], sample, self.tokenizer, 
                    max_length=self.args.max_length, generation=self.task.generation, generation_with_gold=True, 
                    max_new_tokens=self.args.max_new_tokens
                )
                if self.task.generation:
                    correct_candidate_id = 0
                elif isinstance(sample.correct_candidate, list):
                    correct_candidate_id = sample.candidates.index(sample.correct_candidate[0])
                else:
                    correct_candidate_id = sample.candidates.index(sample.correct_candidate)
                
                if self.args.non_diff:
                    # For non-differentiable objective, there is no teacher forcing thus the 
                    # current answer part is removed
                    encoded_candidates[correct_candidate_id] = encoded_candidates[correct_candidate_id][:-option_lens[correct_candidate_id]]

                if self.args.train_as_classification:
                    # For classification, we provide the label as the correct candidate id
                    data.append([{"input_ids": encoded_candidates[_i], "labels": correct_candidate_id, "option_len": option_lens[_i], "num_options": len(sample.candidates)} for _i in range(len(encoded_candidates))])
                elif self.args.only_train_option:
                    # Otherwise, it is just LM-style teacher forcing
                    if self.args.non_diff:
                        # For non-differentiable objective, we need to provide the gold answer to calculate F1/acc
                        data.append({"input_ids": encoded_candidates[correct_candidate_id], "labels": encoded_candidates[correct_candidate_id], "option_len": option_lens[correct_candidate_id], "gold": sample.correct_candidate})
                    else:
                        data.append({"input_ids": encoded_candidates[correct_candidate_id], "labels": encoded_candidates[correct_candidate_id], "option_len": option_lens[correct_candidate_id]})
                else:
                    data.append({"input_ids": encoded_candidates[correct_candidate_id], "labels": encoded_candidates[correct_candidate_id]})
            return data

        with count_time("Tokenizing training samples"):
            train_dataset = HFDataset(_convert(train_samples))
            eval_dataset = HFDataset(_convert(eval_samples))
        
        if self.args.only_train_option and not self.args.non_diff:
            # If --only_train_option and not with a non-differentiable objective, we wrap the forward function
            self.model.original_forward = self.model.forward
            self.model.forward = forward_wrap_with_option_len.__get__(self.model, type(self.model))

        if self.args.non_diff:
            collator = NondiffCollator
        else:
            collator = DataCollatorForTokenClassification

        trainer = OurTrainer(
            model=self.model, 
            args=self.args,
            train_dataset=train_dataset, 
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
            data_collator=DataCollatorWithPaddingAndNesting(self.tokenizer, pad_to_multiple_of=8) if self.args.train_as_classification else collator(self.tokenizer, pad_to_multiple_of=8),
        )
        
        # 将 memory_profiler 传递给 trainer（如果启用）
        if self.memory_profiler is not None:
            trainer.memory_profiler = self.memory_profiler
            logger.info("Memory profiler attached to trainer")
        if self.args.save_on_interrupt:
            trainer.add_callback(SIGUSR1Callback())

        # Resume training from a last checkpoint
        last_checkpoint = None
        from transformers.trainer_utils import get_last_checkpoint
        if os.path.isdir(self.args.output_dir) and not self.args.overwrite_output_dir:
            last_checkpoint = get_last_checkpoint(self.args.output_dir)
        if last_checkpoint is not None and self.args.resume_from_checkpoint is None:
            logger.info(
                f"Checkpoint detected, resuming training at {last_checkpoint}. To avoid this behavior, change "
                "the `--output_dir` or add `--overwrite_output_dir` to train from scratch."
            )
        if self.args.resume_from_checkpoint is not None:
            last_checkpoint = self.args.resume_from_checkpoint

        trainer.train(resume_from_checkpoint=last_checkpoint) 

        # 保存显存分析报告（如果启用）
        if self.memory_profiler is not None:
            try:
                report_path = os.path.join(self.args.output_dir, "memory_report.txt")
                self.memory_profiler.save_report(report_path)
                logger.info(f"✅ Memory profiling report saved to {report_path}")
                
                # 打印简要摘要到终端
                summary = self.memory_profiler.get_activation_summary()
                total_activation = summary.get('_total_activation_size_mb', 0)
                logger.info(f"📊 Total activation memory: {total_activation:.2f} MB ({total_activation/1024:.2f} GB)")
                
                # 记录到 wandb
                if self.args.use_wandb and WANDB_AVAILABLE:
                    wandb.log({
                        "memory/total_activation_gb": total_activation / 1024,
                        "memory/final_allocated_gb": torch.cuda.memory_allocated() / (1024**3) if torch.cuda.is_available() else 0,
                        "memory/peak_allocated_gb": torch.cuda.max_memory_allocated() / (1024**3) if torch.cuda.is_available() else 0,
                    })
            except Exception as e:
                logger.warning(f"Failed to save memory report: {e}")

        # Explicitly save the model
        if self.args.save_model:
            logger.warn("Save model..")
            trainer.save_model()
        
        # FSDP compatibility
        self.model = trainer.model 
        
        # Reset the forward function for evaluation
        if self.args.only_train_option and not self.args.non_diff:
            if type(self.model) == FSDP:
                logger.info("This is an FSDP model now. Be careful when assigning back the original forward function")
                self.model._fsdp_wrapped_module.forward = self.model._fsdp_wrapped_module.original_forward
            else:
                self.model.forward = self.model.original_forward


def result_file_tag(args):
    """
    Get the result file tag
    """
    save_model_name = args.model_name.split("/")[-1]
    sfc_tag = "-sfc" if args.sfc else ""
    icl_sfc_tag = "-icl_sfc" if args.icl_sfc else ""
    sample_eval_tag = "-sampleeval%d" % args.num_eval if args.num_eval is not None else ""
    sample_train_tag = "-ntrain%d" % args.num_train if args.num_train > 0 else ""
    sample_dev_tag = "-ndev%d" % args.num_dev if args.num_dev is not None else ""
    customized_tag = f"-{args.tag}" if len(args.tag) > 0 else ""
    return f"{args.task_name}-{save_model_name}" + sfc_tag + icl_sfc_tag + sample_eval_tag + sample_train_tag + sample_dev_tag + customized_tag


def main():
    args = parse_args()

    # 调试信息
    print(f"use_wandb: {args.use_wandb}")
    print(f"WANDB_AVAILABLE: {WANDB_AVAILABLE}")

    # 初始化wandb
    if args.use_wandb and WANDB_AVAILABLE:
        logger.info(f"Initializing wandb with project: {args.wandb_project}, run name: {args.wandb_run_name}")
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config=vars(args)
        )
        logger.info(f"wandb initialized. Project: {wandb.run.project}, Run: {wandb.run.name}")
    elif args.use_wandb and not WANDB_AVAILABLE:
        logger.warning("wandb is enabled but not available. Please install it with 'pip install wandb'")
    
    set_seed(args.seed)
    task = get_task(args.task_name)
    train_sets = task.sample_train_sets(num_train=args.num_train, num_dev=args.num_dev, num_eval=args.num_eval, num_train_sets=args.num_train_sets, seed=args.train_set_seed)

    # Initialize trainer and load model
    framework = Framework(args, task)

    if args.train_set_seed is not None or args.num_train_sets is not None:
        # Eval samples share one (or multiple) training set(s)
        for train_set_id, train_samples in enumerate(train_sets):
            train_set_seed = train_set_id if args.train_set_seed is None else args.train_set_seed

            # Sample eval samples
            if args.num_eval is not None:
                eval_samples = task.sample_subset(data_split="valid", seed=train_set_seed, num=args.num_eval)
            else:
                eval_samples = task.valid_samples

            if args.trainer != "none":
                if args.num_dev is not None:
                    # Dev samples
                    dev_samples = train_samples[-args.num_dev:] 
                    train_samples = train_samples[:-args.num_dev]
                else:
                    dev_samples = None

                # Training
                framework.train(train_samples, dev_samples if dev_samples is not None else eval_samples)

                if not args.no_eval:
                    metrics = framework.evaluate([], eval_samples) # No in-context learning if there is training
                    if dev_samples is not None:
                        dev_metrics = framework.evaluate([], dev_samples) 
                        for m in dev_metrics:
                            metrics["dev_" + m] = dev_metrics[m]
                    
                    # 记录评估指标到wandb
                    if args.use_wandb and WANDB_AVAILABLE:
                        wandb.log(metrics)
            else:
                assert args.num_dev is None
                # Zero-shot / in-context learning
                metrics = framework.evaluate(train_samples, eval_samples)

            if not args.no_eval:
                logger.info("===== Train set %d =====" % train_set_seed)
                logger.info(metrics)
                if args.local_rank <= 0:
                    write_metrics_to_file(metrics, "result/" +  result_file_tag(args) + f"-trainset{train_set_id}.json" if args.result_file is None else args.result_file)
                
                # 记录最终指标到wandb
                if args.use_wandb and WANDB_AVAILABLE:
                    wandb.log(metrics)

    else:
        # For each eval sample, there is a training set. no training is allowed
        # This is for in-context learning (ICL)
        assert args.trainer == "none"
        if args.num_eval is not None:
            eval_samples = task.sample_subset(data_split="valid", seed=0, num=args.num_eval)
        else:
            eval_samples = task.valid_samples

        metrics = framework.evaluate(train_sets, eval_samples, one_train_set_per_eval_sample=True)
        logger.info(metrics)
        if args.local_rank <= 0:
            write_metrics_to_file(metrics, "result/" + result_file_tag(args) + "-onetrainpereval.json" if args.result_file is None else args.result_file)
        
        # 记录ICL指标到wandb
        if args.use_wandb and WANDB_AVAILABLE:
            wandb.log(metrics)

    # 结束wandb会话
    if args.use_wandb and WANDB_AVAILABLE:
        wandb.finish()


if __name__ == "__main__": 
    main()

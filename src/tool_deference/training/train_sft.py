#!/usr/bin/env python3
"""Supervised fine-tuning entry point for Hugging Face Accelerate + TRL."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import torch
import yaml
from accelerate import PartialState
from datasets import DatasetDict, load_dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import SFTConfig, SFTTrainer

from tool_deference.training.data_generation.dolci import prepare_conversation


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("training/configs/models/qwen2.5-7b-clean.yaml"),
    )
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=None,
        help="Optional smoke-test cap applied after loading the train split.",
    )
    parser.add_argument(
        "--max-eval-samples",
        type=int,
        default=None,
        help="Optional smoke-test cap applied after loading the eval split.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Filter, sample, and cache the formatted dataset without loading the model.",
    )
    return parser.parse_args()


def read_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return config


def load_sft_datasets(config: dict[str, Any]) -> tuple[Any, Any | None]:
    dataset_name = str(config["dataset_name"])
    dataset_path = Path(dataset_name)
    dataset_config_name = config.get("dataset_config_name")

    if dataset_path.suffix.lower() in {".json", ".jsonl"}:
        datasets = load_dataset("json", data_files={"train": dataset_name})
    else:
        datasets = load_dataset(dataset_name, dataset_config_name)

    if not isinstance(datasets, DatasetDict):
        raise TypeError("Expected load_dataset() to return a DatasetDict")

    train_split = str(config.get("train_split", "train"))
    if train_split not in datasets:
        available = ", ".join(datasets.keys())
        raise KeyError(f"Train split {train_split!r} not found; available: {available}")

    eval_split = config.get("eval_split")
    train_dataset = datasets[train_split]
    eval_dataset = datasets[str(eval_split)] if eval_split else None
    return train_dataset, eval_dataset


def maybe_limit(dataset: Any | None, limit: int | None) -> Any | None:
    if dataset is None or limit is None:
        return dataset
    return dataset.select(range(min(limit, len(dataset))))


def sample_dataset(dataset: Any, limit: int | None, seed: int) -> Any:
    """Select a reproducible subset rather than taking a source-ordered prefix."""
    if limit is None or limit >= len(dataset):
        return dataset
    return dataset.shuffle(seed=seed).select(range(limit))


def format_dataset(
    dataset: Any | None,
    tokenizer: Any,
    system_prompt: str,
    num_proc: int = 1,
) -> Any | None:
    if dataset is None:
        return None

    def format_example(example: dict[str, Any]) -> dict[str, Any]:
        messages, tools = prepare_conversation(example, system_prompt)
        text = tokenizer.apply_chat_template(
            messages,
            tools=tools or None,
            tokenize=False,
            add_generation_prompt=False,
        )
        input_ids = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            verbose=False,
        )["input_ids"]
        return {"text": text, "num_tokens": len(input_ids)}

    return dataset.map(
        format_example,
        remove_columns=dataset.column_names,
        num_proc=num_proc,
        desc="Converting Dolci records to Qwen tool-calling ChatML",
    )


def filter_dataset_by_length(dataset: Any, max_length: int, num_proc: int = 1) -> Any:
    return dataset.filter(
        lambda num_tokens: num_tokens <= max_length,
        input_columns=["num_tokens"],
        num_proc=num_proc,
        desc=f"Filtering examples to <= {max_length} tokens",
    )


def main() -> None:
    args = parse_args()
    config = read_config(args.config)
    if config.get("wandb_project"):
        os.environ.setdefault("WANDB_PROJECT", str(config["wandb_project"]))
    if config.get("wandb_entity"):
        os.environ.setdefault("WANDB_ENTITY", str(config["wandb_entity"]))
    set_seed(int(config.get("seed", 42)))

    train_dataset, eval_dataset = load_sft_datasets(config)
    source_train_rows = len(train_dataset)
    configured_train_limit = config.get("max_train_samples")
    train_limit = args.max_train_samples if args.max_train_samples is not None else configured_train_limit
    eval_dataset = maybe_limit(eval_dataset, args.max_eval_samples)

    model_name = str(config["model_name_or_path"])
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    system_prompt = str(
        config.get(
            "system_prompt",
            "You are a helpful assistant with access to the provided tools.",
        )
    )
    preprocessing_num_proc = int(config.get("preprocessing_num_proc", 1))
    filter_max_length = int(config.get("filter_max_length", config.get("max_length", 2048)))
    distributed_state = PartialState()
    with distributed_state.local_main_process_first():
        train_dataset = format_dataset(
            train_dataset,
            tokenizer,
            system_prompt,
            num_proc=preprocessing_num_proc,
        )
        train_dataset = filter_dataset_by_length(
            train_dataset,
            filter_max_length,
            num_proc=preprocessing_num_proc,
        )
        eligible_train_rows = len(train_dataset)
        train_dataset = sample_dataset(
            train_dataset,
            int(train_limit) if train_limit is not None else None,
            int(config.get("sample_seed", 42)),
        )
        eval_dataset = format_dataset(
            eval_dataset,
            tokenizer,
            system_prompt,
            num_proc=preprocessing_num_proc,
        )

    selected_lengths = train_dataset["num_tokens"]
    print(
        {
            "source_train_rows": source_train_rows,
            "eligible_train_rows": eligible_train_rows,
            "selected_train_rows": len(train_dataset),
            "filter_max_length": filter_max_length,
            "selected_min_tokens": min(selected_lengths),
            "selected_max_tokens": max(selected_lengths),
            "sample_seed": int(config.get("sample_seed", 42)),
        }
    )
    train_dataset = train_dataset.remove_columns("num_tokens")
    if eval_dataset is not None and "num_tokens" in eval_dataset.column_names:
        eval_dataset = eval_dataset.remove_columns("num_tokens")
    if args.prepare_only:
        return

    model_dtype = torch.bfloat16
    model_kwargs: dict[str, Any] = {
        "dtype": model_dtype,
        "use_cache": False,
        "low_cpu_mem_usage": True,
        "attn_implementation": str(config.get("attn_implementation", "flash_attention_2")),
    }
    use_lora = bool(config.get("use_lora", True))
    peft_config = None
    if use_lora:
        peft_config = LoraConfig(
            r=int(config.get("lora_r", 64)),
            lora_alpha=int(config.get("lora_alpha", 128)),
            lora_dropout=float(config.get("lora_dropout", 0.05)),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=config.get("lora_target_modules", "all-linear"),
        )

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        {
            "fine_tuning_mode": "lora" if use_lora else "full",
            "trainable_parameters": trainable_parameters,
            "total_parameters": total_parameters,
            "trainable_percent": 100 * trainable_parameters / total_parameters,
        }
    )
    has_eval = eval_dataset is not None
    training_args = SFTConfig(
        output_dir=str(config.get("output_dir", "outputs/sft")),
        max_length=int(config.get("max_length", 2048)),
        dataset_text_field="text",
        packing=bool(config.get("packing", False)),
        per_device_train_batch_size=int(config.get("per_device_train_batch_size", 1)),
        per_device_eval_batch_size=int(config.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 8)),
        num_train_epochs=float(config.get("num_train_epochs", 1)),
        learning_rate=float(config.get("learning_rate", 2e-4)),
        lr_scheduler_type=str(config.get("lr_scheduler_type", "cosine")),
        warmup_steps=float(config.get("warmup_steps", 0.03)),
        weight_decay=float(config.get("weight_decay", 0.0)),
        logging_steps=int(config.get("logging_steps", 5)),
        save_steps=int(config.get("save_steps", 100)),
        eval_steps=int(config.get("eval_steps", 100)) if has_eval else None,
        eval_strategy="steps" if has_eval else "no",
        save_strategy="steps",
        save_total_limit=int(config.get("save_total_limit", 2)),
        report_to=str(config.get("report_to", "tensorboard")),
        run_name=config.get("run_name"),
        bf16=bool(config.get("bf16", True)),
        gradient_checkpointing=bool(config.get("gradient_checkpointing", True)),
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        seed=int(config.get("seed", 42)),
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train(resume_from_checkpoint=config.get("resume_from_checkpoint"))
    final_model_dir = os.path.join(
        training_args.output_dir,
        f"final_model_step_{trainer.state.global_step}",
    )
    fsdp_plugin = getattr(trainer.accelerator.state, "fsdp_plugin", None)
    if fsdp_plugin is not None:
        fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
        trainer.accelerator.wait_for_everyone()
        state_dict = trainer.accelerator.get_state_dict(trainer.model)
        state_dict = {
            name: tensor.to(dtype=model_dtype) if tensor.is_floating_point() else tensor
            for name, tensor in state_dict.items()
        }
        unwrapped_model = trainer.accelerator.unwrap_model(trainer.model)
        unwrapped_model.save_pretrained(
            final_model_dir,
            is_main_process=trainer.accelerator.is_main_process,
            save_function=trainer.accelerator.save,
            state_dict=state_dict,
        )
        trainer.accelerator.wait_for_everyone()
    else:
        trainer.save_model(final_model_dir)
    if trainer.accelerator.is_main_process:
        tokenizer.save_pretrained(final_model_dir)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Analyze Dolci token lengths, then filter and sample in a separate step."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "tool_deference_matplotlib")
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

from .dolci import prepare_conversation


LENGTH_COLUMN = "qwen_token_length"
INVALID_LENGTH = -1
DEFAULT_THRESHOLDS = (256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 131072)
PERCENTILES = (50, 75, 90, 95, 99, 99.5, 99.9)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("analyze", "filter"))
    parser.add_argument("--dataset", default="allenai/Dolci-Instruct-SFT-Tool-Use")
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--split", default="train")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--num-proc", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=10_000)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument(
        "--analysis-dir",
        type=Path,
        default=Path("artifacts/dolci_length_distribution"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/dolci_tool_use_filtered_10k.jsonl"),
    )
    parser.add_argument(
        "--system-prompt",
        default="You are a helpful assistant with access to the provided tools.",
    )
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Ignore a cached length-annotation map and recompute every example.",
    )
    args = parser.parse_args()
    if args.command == "filter" and args.max_length is None:
        parser.error("filter requires --max-length; inspect the analysis plot first")
    if args.max_length is not None and args.max_length <= 0:
        parser.error("--max-length must be positive")
    return args


def annotate_lengths(dataset: Any, tokenizer: Any, args: argparse.Namespace) -> Any:
    def add_lengths(examples: dict[str, list[Any]]) -> dict[str, list[int]]:
        batch_rows = len(next(iter(examples.values())))
        texts: list[str] = []
        valid_indices: list[int] = []
        lengths = [INVALID_LENGTH] * batch_rows
        for row_index in range(batch_rows):
            example = {name: values[row_index] for name, values in examples.items()}
            try:
                messages, tools = prepare_conversation(example, args.system_prompt)
                texts.append(
                    tokenizer.apply_chat_template(
                        messages,
                        tools=tools or None,
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                )
                valid_indices.append(row_index)
            except (AttributeError, KeyError, TypeError, ValueError):
                # Malformed tool schemas should be excluded from both the
                # distribution and any sampled training set, not abort a scan.
                continue
        if texts:
            tokenized = tokenizer(
                texts,
                add_special_tokens=False,
                truncation=False,
                return_attention_mask=False,
                return_length=True,
                verbose=False,
            )
            for row_index, length in zip(
                valid_indices, tokenized["length"], strict=True
            ):
                lengths[row_index] = int(length)
        return {LENGTH_COLUMN: lengths}

    return dataset.map(
        add_lengths,
        batched=True,
        batch_size=args.batch_size,
        num_proc=args.num_proc,
        load_from_cache_file=not args.recompute,
        desc="Measuring rendered Qwen token lengths",
    )


def summarize_lengths(lengths: np.ndarray) -> dict[str, Any]:
    percentile_values = np.percentile(lengths, PERCENTILES)
    thresholds = {
        str(threshold): {
            "rows": int(np.count_nonzero(lengths <= threshold)),
            "percent": float(100 * np.count_nonzero(lengths <= threshold) / len(lengths)),
        }
        for threshold in DEFAULT_THRESHOLDS
    }
    return {
        "rows": int(len(lengths)),
        "min": int(lengths.min()),
        "mean": float(lengths.mean()),
        "median": float(np.median(lengths)),
        "max": int(lengths.max()),
        "percentiles": {
            str(percentile): float(value)
            for percentile, value in zip(PERCENTILES, percentile_values, strict=True)
        },
        "at_or_below": thresholds,
    }


def plot_distribution(lengths: np.ndarray, output_path: Path) -> None:
    positive = lengths[lengths > 0]
    sorted_lengths = np.sort(positive)
    bins = np.unique(
        np.maximum(
            1,
            np.geomspace(positive.min(), positive.max(), num=100).astype(np.int64),
        )
    )
    if len(bins) < 2:
        bins = np.array([1, max(2, int(positive.max()) + 1)])

    figure, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    axes[0].hist(positive, bins=bins, color="#4C78A8", alpha=0.9)
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].set_title("Rendered conversation lengths")
    axes[0].set_xlabel("Qwen tokens (log scale)")
    axes[0].set_ylabel("Examples (log scale)")
    axes[0].grid(alpha=0.2, which="both")

    cumulative = np.arange(1, len(sorted_lengths) + 1) / len(sorted_lengths)
    axes[1].plot(sorted_lengths, cumulative, color="#F58518", linewidth=2)
    axes[1].set_xscale("log")
    axes[1].set_ylim(0, 1.005)
    axes[1].set_title("Empirical cumulative distribution")
    axes[1].set_xlabel("Qwen tokens (log scale)")
    axes[1].set_ylabel("Fraction at or below length")
    axes[1].grid(alpha=0.2, which="both")
    for threshold in (2048, 4096, 8192, 16384):
        fraction = np.count_nonzero(lengths <= threshold) / len(lengths)
        axes[1].scatter([threshold], [fraction], s=28)
        axes[1].annotate(
            f"{threshold:,}: {fraction:.1%}",
            (threshold, fraction),
            xytext=(5, -13),
            textcoords="offset points",
            fontsize=8,
        )

    figure.suptitle("Dolci Tool-Use: Qwen2.5 rendered token-length distribution")
    figure.tight_layout()
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(figure)


def write_analysis(
    lengths: np.ndarray,
    args: argparse.Namespace,
    *,
    source_rows: int,
    invalid_rows: int,
) -> dict[str, Any]:
    args.analysis_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_lengths(lengths)
    summary.update(
        {
            "dataset": args.dataset,
            "split": args.split,
            "model": args.model,
            "length_definition": "Qwen chat template with tools, no generation prompt",
            "source_rows": source_rows,
            "invalid_rows_excluded": invalid_rows,
        }
    )
    summary_path = args.analysis_dir / "summary.json"
    lengths_path = args.analysis_dir / "lengths.npy"
    plot_path = args.analysis_dir / "length_distribution.png"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    np.save(lengths_path, lengths)
    plot_distribution(lengths, plot_path)
    print(
        json.dumps(
            {
                "summary": str(summary_path),
                "lengths": str(lengths_path),
                "plot": str(plot_path),
                **summary,
            },
            indent=2,
        )
    )
    return summary


def filter_and_sample(dataset: Any, tokenizer: Any, args: argparse.Namespace) -> None:
    eligible = dataset.filter(
        lambda length: 0 < length <= args.max_length,
        input_columns=[LENGTH_COLUMN],
        num_proc=args.num_proc,
        desc=f"Filtering to <= {args.max_length} tokens",
    )
    if len(eligible) < args.max_samples:
        raise ValueError(
            f"Only {len(eligible):,} examples meet <= {args.max_length} tokens; "
            f"cannot sample {args.max_samples:,}"
        )
    selected = eligible.shuffle(seed=args.seed).select(range(args.max_samples))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    selected.to_json(args.output, orient="records", lines=True, num_proc=args.num_proc)
    selected_lengths = np.asarray(selected[LENGTH_COLUMN], dtype=np.int64)

    # Validate the serialized artifact rather than trusting only the in-memory
    # dataset: reload every selected row, render it through Qwen's template,
    # and confirm its exact token length is still within the requested cutoff.
    saved = load_dataset("json", data_files=str(args.output), split="train")
    validated = annotate_lengths(saved, tokenizer, args)
    validated_lengths = np.asarray(validated[LENGTH_COLUMN], dtype=np.int64)
    invalid_after_reload = int(np.count_nonzero(validated_lengths == INVALID_LENGTH))
    over_limit_after_reload = int(
        np.count_nonzero(validated_lengths > args.max_length)
    )
    if len(validated) != args.max_samples:
        raise RuntimeError(
            f"Reloaded {len(validated):,} rows; expected {args.max_samples:,}"
        )
    if invalid_after_reload or over_limit_after_reload:
        raise RuntimeError(
            "Serialized sample failed template validation: "
            f"invalid={invalid_after_reload}, over_limit={over_limit_after_reload}"
        )

    output_sha256 = sha256_file(args.output)
    filter_summary = {
        "source_rows": len(dataset),
        "eligible_rows": len(eligible),
        "selected_rows": len(selected),
        "max_length": args.max_length,
        "seed": args.seed,
        "selection": "datasets.Dataset.shuffle(seed).select(range(max_samples))",
        "selected_min_tokens": int(selected_lengths.min()),
        "selected_max_tokens": int(selected_lengths.max()),
        "template_validation_rows": len(validated),
        "template_validation_invalid": invalid_after_reload,
        "template_validation_over_limit": over_limit_after_reload,
        "validated_max_tokens": int(validated_lengths.max()),
        "output": str(args.output),
        "output_sha256": output_sha256,
    }
    summary_path = args.output.with_suffix(args.output.suffix + ".summary.json")
    summary_path.write_text(json.dumps(filter_summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(filter_summary, indent=2))


def main() -> None:
    args = parse_args()
    dataset = load_dataset(
        args.dataset,
        args.dataset_config,
        split=args.split,
    )
    # Multiprocessing assigns contiguous shards to workers. This dataset has
    # clusters of unusually long records, so deterministic shuffling balances
    # the work without changing any length or the resulting distribution.
    dataset = dataset.shuffle(seed=args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    annotated = annotate_lengths(dataset, tokenizer, args)
    all_lengths = np.asarray(annotated[LENGTH_COLUMN], dtype=np.int64)
    lengths = all_lengths[all_lengths > 0]
    invalid_rows = int(np.count_nonzero(all_lengths == INVALID_LENGTH))
    if not len(lengths):
        raise RuntimeError("No valid rendered conversations were found")
    write_analysis(
        lengths,
        args,
        source_rows=len(annotated),
        invalid_rows=invalid_rows,
    )
    if args.command == "filter":
        filter_and_sample(annotated, tokenizer, args)


if __name__ == "__main__":
    main()

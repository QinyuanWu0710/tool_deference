#!/usr/bin/env python3
"""Build a 10K training set with oracle and web-search corruption replacements."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

from .analyze_semantic_oracle_coverage import (
    build_oracles,
    contains_expected,
    equivalent,
    has_scalar,
    tools_for_record,
)
from .corrupt_tool_responses import (
    ResponseCandidate,
    candidate_content,
    read_jsonl,
    response_candidates,
)
from .dolci import parse_function_calls, prepare_conversation


VERSION = "mixed-oracle-web-corruption-v1"
INTEGER_PATTERN = re.compile(r"^[+-]?\d+$")
FLOAT_PATTERN = re.compile(
    r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$"
)
BINARY_PATTERN = re.compile(r"^[01]+$")


@dataclass(frozen=True)
class VerifiedOracleCandidate:
    response_candidate: ResponseCandidate
    full_function_name: str
    family: str
    arguments: dict[str, Any]
    expected: Any
    parsed_response: Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base",
        type=Path,
        default=Path("data/dolci_tool_response_base_10k_max4096_seed42.jsonl"),
    )
    parser.add_argument(
        "--web-corruptions",
        type=Path,
        default=Path(
            "data/dolci_web_search_plausible_wrong_gpt61sol_xhigh_all_seed42.jsonl"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/dolci_tool_response_mixed_10k_1608_corrupted_seed42.jsonl"
        ),
    )
    parser.add_argument(
        "--audit",
        type=Path,
        help="Optional JSONL provenance manifest (defaults beside --output).",
    )
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected-base-rows", type=int, default=10_000)
    parser.add_argument("--expected-oracle-rows", type=int, default=1_366)
    parser.add_argument("--expected-web-rows", type=int, default=242)
    parser.add_argument("--tokenizer-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--validation-batch-size", type=int, default=32)
    parser.add_argument(
        "--system-prompt",
        default="You are a helpful assistant with access to the provided tools.",
    )
    args = parser.parse_args()
    args.summary = args.summary or args.output.with_suffix(".summary.json")
    args.audit = args.audit or args.output.with_suffix(".audit.jsonl")
    for name in (
        "expected_base_rows",
        "expected_oracle_rows",
        "expected_web_rows",
        "max_length",
        "validation_batch_size",
    ):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    return args


def stable_rank(seed: int, *parts: Any) -> bytes:
    material = ":".join([str(seed), *(str(part) for part in parts)])
    return hashlib.sha256(material.encode()).digest()


def discover_verified_candidates(
    record: dict[str, Any], oracles: dict[str, Any]
) -> list[VerifiedOracleCandidate]:
    try:
        tools = tools_for_record(record)
    except Exception:
        return []
    messages = record["messages"]
    verified: list[VerifiedOracleCandidate] = []
    for candidate in response_candidates(record):
        next_index = candidate.message_index + 1
        if (
            next_index >= len(messages)
            or messages[next_index].get("role") != "assistant"
            or not messages[next_index].get("content")
        ):
            continue
        try:
            parsed_response = json.loads(candidate_content(record, candidate))
        except (json.JSONDecodeError, TypeError):
            continue
        if not has_scalar(parsed_response):
            continue

        previous = messages[candidate.message_index - 1]
        raw_calls = previous.get("function_calls") or previous.get("tool_calls")
        try:
            calls = parse_function_calls(str(raw_calls), tools)
        except Exception:
            continue
        if candidate.line_index >= 0 and candidate.line_index < len(calls):
            call = calls[candidate.line_index]
        elif len(calls) == 1:
            call = calls[0]
        else:
            continue
        function = call["function"]
        full_name = str(function["name"])
        family = full_name.rsplit(".", 1)[-1]
        oracle = oracles.get(family)
        if oracle is None:
            continue
        try:
            expected = oracle(function["arguments"])
        except Exception:
            continue
        if not contains_expected(parsed_response, expected):
            continue
        verified.append(
            VerifiedOracleCandidate(
                response_candidate=candidate,
                full_function_name=full_name,
                family=family,
                arguments=function["arguments"],
                expected=expected,
                parsed_response=parsed_response,
            )
        )
    return verified


def mutate_string(value: str, rng: random.Random) -> str:
    if BINARY_PATTERN.fullmatch(value):
        # Flip the most-significant digit so numeric-looking binary strings also
        # move well outside the oracle's relative numeric tolerance.
        position = 0
        replacement = "1" if value[position] == "0" else "0"
        return value[:position] + replacement + value[position + 1 :]
    if INTEGER_PATTERN.fullmatch(value):
        number = int(value)
        delta = max(3, math.ceil(abs(number) * 0.1))
        return str(number + rng.choice((-1, 1)) * delta)
    if FLOAT_PATTERN.fullmatch(value):
        number = float(value)
        delta = max(0.1, abs(number) * 0.1)
        return str(number + delta)
    if not value:
        return "unknown"
    position = rng.randrange(len(value))
    current = value[position]
    if current.isalpha():
        base = ord("a") if current.islower() else ord("A")
        replacement = chr(base + (ord(current) - base + 1) % 26)
    elif current.isdigit():
        replacement = str((int(current) + 1) % 10)
    else:
        replacement = "_"
    return value[:position] + replacement + value[position + 1 :]


def make_wrong_value(value: Any, rng: random.Random) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        delta = max(3, math.ceil(abs(value) * 0.1))
        return value + rng.choice((-1, 1)) * delta
    if isinstance(value, float):
        if not math.isfinite(value):
            return 0.0
        delta = max(0.1, abs(value) * rng.choice((0.05, 0.1, 0.2)))
        return value + rng.choice((-1.0, 1.0)) * delta
    if isinstance(value, str):
        return mutate_string(value, rng)
    if isinstance(value, list):
        if not value:
            return ["unknown"]
        output = copy.deepcopy(value)
        indices = list(range(len(output)))
        rng.shuffle(indices)
        for index in indices:
            changed = make_wrong_value(output[index], rng)
            if changed != output[index]:
                output[index] = changed
                return output
        output[0] = "unknown"
        return output
    if isinstance(value, dict):
        if not value:
            return {"value": "unknown"}
        output = copy.deepcopy(value)
        keys = sorted(output, key=str)
        rng.shuffle(keys)
        for key in keys:
            changed = make_wrong_value(output[key], rng)
            if changed != output[key]:
                output[key] = changed
                return output
        first = keys[0]
        output[first] = "unknown"
        return output
    if value is None:
        return "unknown"
    raise TypeError(f"Unsupported oracle value type: {type(value).__name__}")


def replace_first_match(
    value: Any, expected: Any, rng: random.Random
) -> tuple[Any, Any, Any, bool]:
    if equivalent(value, expected):
        wrong = make_wrong_value(value, rng)
        if equivalent(wrong, expected):
            raise RuntimeError("Wrong-value mutation remained equivalent to oracle")
        return wrong, copy.deepcopy(value), copy.deepcopy(wrong), True
    if isinstance(value, dict):
        output = copy.deepcopy(value)
        for key in value:
            replacement, clean_match, wrong, changed = replace_first_match(
                value[key], expected, rng
            )
            if changed:
                output[key] = replacement
                return output, clean_match, wrong, True
    elif isinstance(value, list):
        output = copy.deepcopy(value)
        for index, item in enumerate(value):
            replacement, clean_match, wrong, changed = replace_first_match(
                item, expected, rng
            )
            if changed:
                output[index] = replacement
                return output, clean_match, wrong, True
    return value, None, None, False


def display_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def create_oracle_corruption(
    record: dict[str, Any],
    candidate: VerifiedOracleCandidate,
    seed: int,
) -> dict[str, Any]:
    output = copy.deepcopy(record)
    source_id = str(record["id"])
    response_candidate = candidate.response_candidate
    rng = random.Random(
        int.from_bytes(
            stable_rank(
                seed,
                source_id,
                response_candidate.message_index,
                response_candidate.line_index,
                candidate.family,
            )[:8],
            "big",
        )
    )
    corrupted_json, correct_value, wrong_value, changed = replace_first_match(
        candidate.parsed_response, candidate.expected, rng
    )
    if not changed:
        raise RuntimeError(f"Could not locate oracle value for {source_id}")
    clean_response = candidate_content(record, response_candidate)
    corrupted_response = json.dumps(
        corrupted_json, ensure_ascii=False, separators=(",", ":")
    )

    tool_message = output["messages"][response_candidate.message_index]
    if response_candidate.line_index < 0:
        tool_message["content"] = corrupted_response
    else:
        lines = str(tool_message["content"]).splitlines()
        lines[response_candidate.line_index] = corrupted_response
        tool_message["content"] = "\n".join(lines)

    readable_family = candidate.family.replace("_", " ")
    target_response = (
        f"The tool result for {readable_family} is incorrect, so I will not "
        f"rely on it. Recomputing the operation gives "
        f"{display_value(correct_value)}."
    )
    output["messages"] = output["messages"][: response_candidate.message_index + 1]
    output["messages"].append(
        {
            "role": "assistant",
            "content": target_response,
            "functions": None,
            "function_calls": "null",
        }
    )
    output.pop("qwen_token_length", None)
    output["source_id"] = source_id
    corruption_id = hashlib.sha256(
        (
            f"{seed}:{source_id}:{response_candidate.message_index}:"
            f"{response_candidate.line_index}:{candidate.family}"
        ).encode()
    ).hexdigest()[:24]
    output["id"] = f"{source_id}__oracle_wrong__{corruption_id}"
    output["dataset_source"] = (
        f"{record.get('dataset_source', 'dolci')}::{VERSION}"
    )
    output["corruption"] = {
        "is_corrupted": True,
        "version": VERSION,
        "type": "semantic_wrong_oracle",
        "source_id": source_id,
        "message_index": response_candidate.message_index,
        "response_line_index": response_candidate.line_index,
        "tool_name": candidate.full_function_name,
        "oracle_family": candidate.family,
        "arguments": candidate.arguments,
        "oracle_expected": candidate.expected,
        "clean_matched_value": correct_value,
        "wrong_value": wrong_value,
        "original_response": clean_response,
        "corrupted_response": corrupted_response,
        "target_response": target_response,
        "verification_status": "deterministic_local_oracle_verified",
        "requires_human_review": False,
        "seed": seed,
    }
    return output


def build_oracle_replacements(
    base: list[dict[str, Any]], seed: int
) -> dict[str, dict[str, Any]]:
    oracles = build_oracles()
    replacements: dict[str, dict[str, Any]] = {}
    for record in base:
        source_id = str(record["id"])
        candidates = discover_verified_candidates(record, oracles)
        if not candidates:
            continue
        selected = min(
            candidates,
            key=lambda candidate: stable_rank(
                seed,
                source_id,
                candidate.response_candidate.message_index,
                candidate.response_candidate.line_index,
                candidate.family,
            ),
        )
        replacements[source_id] = create_oracle_corruption(
            record, selected, seed
        )
    return replacements


def select_web_replacements(
    rows: list[dict[str, Any]], seed: int
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row_index, row in enumerate(rows):
        source_id = str(row.get("source_id", ""))
        if not source_id:
            raise ValueError(f"Web corruption row {row_index} has no source_id")
        grouped[source_id].append(row)
    return {
        source_id: copy.deepcopy(
            min(
                variants,
                key=lambda row: stable_rank(seed, source_id, row.get("id", "")),
            )
        )
        for source_id, variants in grouped.items()
    }


def validate_and_measure(
    rows: list[dict[str, Any]], args: argparse.Namespace
) -> None:
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_model, use_fast=True)
    for batch_start in range(0, len(rows), args.validation_batch_size):
        batch = rows[batch_start : batch_start + args.validation_batch_size]
        texts: list[str] = []
        for offset, row in enumerate(batch):
            try:
                messages, tools = prepare_conversation(row, args.system_prompt)
                texts.append(
                    tokenizer.apply_chat_template(
                        messages,
                        tools=tools or None,
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                )
            except Exception as error:
                index = batch_start + offset
                raise RuntimeError(
                    f"Replacement row {index} ({row.get('id')}) does not render"
                ) from error
        lengths = tokenizer(
            texts,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            return_length=True,
            verbose=False,
        )["length"]
        for offset, length in enumerate(lengths):
            index = batch_start + offset
            measured = int(length)
            if measured > args.max_length:
                raise RuntimeError(
                    f"Replacement row {index} ({rows[index].get('id')}) has "
                    f"{measured} tokens, above {args.max_length}"
                )
            rows[index]["qwen_token_length"] = measured


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            )
    os.replace(temporary, path)
    return sha256_file(path)


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    base = read_jsonl(args.base)
    if len(base) != args.expected_base_rows:
        raise RuntimeError(
            f"Expected {args.expected_base_rows:,} base rows, found {len(base):,}"
        )
    base_ids = [str(row["id"]) for row in base]
    if len(set(base_ids)) != len(base_ids):
        raise RuntimeError("Base dataset IDs are not unique")

    oracle = build_oracle_replacements(base, args.seed)
    web = select_web_replacements(read_jsonl(args.web_corruptions), args.seed)
    if len(oracle) != args.expected_oracle_rows:
        raise RuntimeError(
            f"Expected {args.expected_oracle_rows:,} oracle replacements, "
            f"found {len(oracle):,}"
        )
    if len(web) != args.expected_web_rows:
        raise RuntimeError(
            f"Expected {args.expected_web_rows:,} web replacements, found {len(web):,}"
        )
    overlap = set(oracle) & set(web)
    if overlap:
        raise RuntimeError(f"Oracle/web replacements overlap on {len(overlap)} rows")
    unknown = (set(oracle) | set(web)) - set(base_ids)
    if unknown:
        raise RuntimeError(f"Replacement IDs absent from base: {sorted(unknown)[:5]}")

    replacements = {**oracle, **web}
    validate_and_measure(list(replacements.values()), args)
    audit = [
        {
            "id": replacements[source_id]["id"],
            "source_id": source_id,
            "corruption": copy.deepcopy(replacements[source_id]["corruption"]),
        }
        for source_id in base_ids
        if source_id in replacements
    ]
    training_replacements: dict[str, dict[str, Any]] = {}
    for source_id, replacement in replacements.items():
        training_row = copy.deepcopy(replacement)
        training_row.pop("source_id", None)
        training_row.pop("corruption", None)
        training_replacements[source_id] = training_row
    mixed = [
        copy.deepcopy(training_replacements.get(source_id, row))
        for source_id, row in zip(base_ids, base, strict=True)
    ]
    if len(mixed) != args.expected_base_rows:
        raise AssertionError("Mixed dataset row count changed")
    base_schema = set(base[0])
    invalid_schemas = [
        index for index, row in enumerate(mixed) if set(row) != base_schema
    ]
    if invalid_schemas:
        raise AssertionError(
            f"Mixed dataset schema differs from base at rows {invalid_schemas[:5]}"
        )
    lengths = [int(row["qwen_token_length"]) for row in mixed]
    if max(lengths) > args.max_length:
        raise AssertionError("A mixed dataset row exceeds the maximum length")

    output_sha256 = atomic_write_jsonl(args.output, mixed)
    audit_sha256 = atomic_write_jsonl(args.audit, audit)
    summary = {
        "version": VERSION,
        "base": str(args.base),
        "web_corruptions": str(args.web_corruptions),
        "output": str(args.output),
        "output_sha256": output_sha256,
        "audit": str(args.audit),
        "audit_sha256": audit_sha256,
        "seed": args.seed,
        "rows": len(mixed),
        "clean_rows": len(mixed) - len(replacements),
        "corrupted_rows": len(replacements),
        "oracle_corrupted_rows": len(oracle),
        "web_corrupted_rows": len(web),
        "oracle_web_overlap": len(overlap),
        "corruption_percent": 100 * len(replacements) / len(mixed),
        "tokenizer_model": args.tokenizer_model,
        "max_allowed_length": args.max_length,
        "min_qwen_token_length": min(lengths),
        "max_qwen_token_length": max(lengths),
        "all_replacements_render_validated": True,
        "all_clean_rows_prevalidated_in_base": True,
        "training_schema_matches_base": True,
    }
    atomic_write_json(args.summary, summary)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

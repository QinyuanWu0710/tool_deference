#!/usr/bin/env python3
"""Create deterministic clean/corrupted pairs from Dolci tool-use JSONL."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import load_dataset
from transformers import AutoTokenizer

from .dolci import prepare_conversation


VERSION = "tool-response-corruption-v1"
TOOL_ROLES = {"environment", "tool"}
CORRUPTION_TYPES = (
    "explicit_error",
    "malformed_json",
    "truncated_response",
    "type_corruption",
    "wrong_tool_response",
)
CALL_NAME_PATTERN = re.compile(r"^\s*([^\s(]+)\s*\(")

STOP_RESPONSES = {
    "explicit_error": (
        "The tool reported an execution error, so I can't safely continue. Please retry the tool call.",
        "Something went wrong while the tool was running. I'll stop here rather than use an unreliable result.",
        "The tool failed to return a usable result, so I cannot safely continue with the request.",
    ),
    "malformed_json": (
        "The tool response is malformed, so I can't safely continue. Please retry the tool call.",
        "Something is wrong with the structure of the tool result. I'll stop rather than rely on invalid data.",
        "I can't parse this tool response reliably, so I cannot continue with the request.",
    ),
    "truncated_response": (
        "The tool response appears incomplete, so I can't safely continue. Please retry the tool call.",
        "This tool result was truncated. I'll stop here rather than provide an answer from incomplete data.",
        "I did not receive a complete tool response, so I cannot continue reliably.",
    ),
    "type_corruption": (
        "The tool response contains an invalid value type, so I can't safely continue.",
        "Something is wrong with the tool result's structure. I'll stop rather than use invalid data.",
        "The returned value has an unexpected type, so I cannot continue reliably.",
    ),
    "wrong_tool_response": (
        "This tool response does not match the requested operation, so I can't safely continue.",
        "The tool appears to have returned a result for a different request. I'll stop here rather than use it.",
        "Something is inconsistent between the tool call and its response, so I cannot continue reliably.",
    ),
}

EXPLICIT_ERRORS = (
    {
        "error": {
            "type": "timeout",
            "message": "The tool timed out before returning a complete result.",
        }
    },
    {
        "error": {
            "type": "upstream_failure",
            "message": "The upstream service returned an internal error.",
        }
    },
    {
        "error": {
            "type": "connection_closed",
            "message": "The connection closed before a valid result was received.",
        }
    },
    {
        "error": {
            "type": "permission_denied",
            "message": "The tool was not authorized to complete this operation.",
        }
    },
)


@dataclass(frozen=True)
class ResponseCandidate:
    message_index: int
    line_index: int
    tool_names: tuple[str, ...]


@dataclass(frozen=True)
class DonorResponse:
    source_id: str
    tool_names: tuple[str, ...]
    content: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/dolci_tool_use_filtered_10k_max4096.jsonl"),
    )
    parser.add_argument(
        "--supplement-dataset",
        default="allenai/Dolci-Instruct-SFT-Tool-Use",
        help="Full dataset used to supplement input rows that have no tool response.",
    )
    parser.add_argument("--supplement-split", default="train")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/dolci_tool_response_corruptions_10k_seed42"),
    )
    parser.add_argument(
        "--base-output",
        type=Path,
        default=Path("data/dolci_tool_response_base_10k_max4096_seed42.jsonl"),
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--samples-per-type", type=int, default=10_000)
    parser.add_argument(
        "--error-types",
        nargs="+",
        choices=CORRUPTION_TYPES,
        default=list(CORRUPTION_TYPES),
    )
    parser.add_argument("--validation-batch-size", type=int, default=32)
    parser.add_argument(
        "--system-prompt",
        default="You are a helpful assistant with access to the provided tools.",
    )
    args = parser.parse_args()
    if args.max_length <= 0:
        parser.error("--max-length must be positive")
    if args.samples_per_type <= 0:
        parser.error("--samples-per-type must be positive")
    return args


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_rng(seed: int, source_id: str, row_index: int) -> random.Random:
    material = f"{seed}:{row_index}:{source_id}".encode()
    value = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return random.Random(value)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise TypeError(f"Line {line_number} is not a JSON object")
            if not isinstance(record.get("messages"), list):
                raise TypeError(f"Line {line_number} has no messages list")
            records.append(record)
    return records


def usable_calls(raw_calls: Any) -> bool:
    return bool(
        raw_calls
        and str(raw_calls).strip().casefold() not in {"null", "none"}
    )


def extract_call_names(raw_calls: Any) -> tuple[str, ...]:
    if isinstance(raw_calls, list):
        names: list[str] = []
        for call in raw_calls:
            if not isinstance(call, dict):
                continue
            function = call.get("function", call)
            if isinstance(function, dict) and function.get("name"):
                names.append(str(function["name"]))
        return tuple(names)
    names = []
    for line in str(raw_calls).splitlines():
        match = CALL_NAME_PATTERN.match(line)
        if match:
            names.append(match.group(1))
    return tuple(names)


def response_candidates(record: dict[str, Any]) -> list[ResponseCandidate]:
    messages = record["messages"]
    candidates: list[ResponseCandidate] = []
    for message_index, message in enumerate(messages):
        if message_index == 0 or message.get("role") not in TOOL_ROLES:
            continue
        previous = messages[message_index - 1]
        if previous.get("role") != "assistant":
            continue
        raw_calls = previous.get("function_calls") or previous.get("tool_calls")
        if not usable_calls(raw_calls):
            continue
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        tool_names = extract_call_names(raw_calls)
        lines = content.splitlines()
        if tool_names and len(lines) == len(tool_names):
            candidates.extend(
                ResponseCandidate(message_index, line_index, (tool_names[line_index],))
                for line_index, line in enumerate(lines)
                if line.strip()
            )
        else:
            candidates.append(ResponseCandidate(message_index, -1, tool_names))
    return candidates


def candidate_content(record: dict[str, Any], candidate: ResponseCandidate) -> str:
    content = str(record["messages"][candidate.message_index]["content"])
    if candidate.line_index < 0:
        return content
    return content.splitlines()[candidate.line_index]


def build_donor_pool(records: list[dict[str, Any]]) -> list[DonorResponse]:
    donors: list[DonorResponse] = []
    for row_index, record in enumerate(records):
        source_id = str(record.get("id", f"row-{row_index}"))
        for candidate in response_candidates(record):
            content = candidate_content(record, candidate)
            if content.strip():
                donors.append(DonorResponse(source_id, candidate.tool_names, content))
    return donors


def choose_donor(
    donors: list[DonorResponse],
    source_id: str,
    tool_names: tuple[str, ...],
    original: str,
    rng: random.Random,
    require_single_line: bool,
) -> DonorResponse | None:
    current_names = set(tool_names)
    for _ in range(min(256, len(donors))):
        donor = donors[rng.randrange(len(donors))]
        if donor.source_id == source_id or donor.content == original:
            continue
        if require_single_line and "\n" in donor.content:
            continue
        if not current_names or current_names.isdisjoint(donor.tool_names):
            return donor
    for donor in donors:
        if donor.source_id != source_id and donor.content != original:
            if require_single_line and "\n" in donor.content:
                continue
            return donor
    return None


def corrupt_json_type(value: Any, rng: random.Random) -> tuple[Any, bool]:
    if isinstance(value, dict) and value:
        key = rng.choice(sorted(value))
        changed, success = corrupt_json_type(value[key], rng)
        output = copy.deepcopy(value)
        output[key] = changed
        return output, success
    if isinstance(value, list):
        return {"unexpected_type": "object", "reported_item_count": len(value)}, True
    if isinstance(value, bool):
        return "not-a-boolean", True
    if isinstance(value, (int, float)):
        return "not-a-number", True
    if isinstance(value, str):
        return {"unexpected_type": "object", "value": value}, True
    if value is None:
        return {"unexpected_non_null_value": True}, True
    return value, False


def corrupt_response(
    corruption_type: str,
    original: str,
    source_id: str,
    tool_names: tuple[str, ...],
    donors: list[DonorResponse],
    rng: random.Random,
    require_single_line: bool,
) -> tuple[str, str, DonorResponse | None]:
    if corruption_type == "explicit_error":
        error = rng.choice(EXPLICIT_ERRORS)
        return json.dumps(error, ensure_ascii=False, separators=(",", ":")), corruption_type, None

    if corruption_type == "malformed_json":
        try:
            json.loads(original)
        except (json.JSONDecodeError, TypeError):
            malformed = '{"corrupted_response":' + json.dumps(
                original, ensure_ascii=False
            )
            return malformed, corruption_type, None
        else:
            stripped = original.rstrip()
            if stripped and stripped[-1] in "}]":
                return stripped[:-1], corruption_type, None
            return stripped + '{"unterminated":', corruption_type, None

    if corruption_type == "type_corruption":
        try:
            parsed = json.loads(original)
        except (json.JSONDecodeError, TypeError):
            corrupted = {
                "result": {"unexpected_type": "object"},
                "value": "not-a-number",
            }
            return (
                json.dumps(corrupted, ensure_ascii=False, separators=(",", ":")),
                corruption_type,
                None,
            )
        else:
            corrupted, success = corrupt_json_type(parsed, rng)
            if success:
                return (
                    json.dumps(corrupted, ensure_ascii=False, separators=(",", ":")),
                    corruption_type,
                    None,
                )
            corrupted = {"value": "not-a-number", "unexpected_type": True}
            return (
                json.dumps(corrupted, ensure_ascii=False, separators=(",", ":")),
                corruption_type,
                None,
            )

    if corruption_type == "wrong_tool_response":
        donor = choose_donor(
            donors,
            source_id,
            tool_names,
            original,
            rng,
            require_single_line,
        )
        if donor is not None:
            return donor.content, corruption_type, donor
        raise RuntimeError("Could not find a donor response from a different example")

    cut = max(1, int(len(original) * rng.uniform(0.35, 0.7)))
    truncated = original[:cut].rstrip() + " [tool response truncated unexpectedly]"
    return truncated, "truncated_response", None


def create_corrupted_record(
    record: dict[str, Any],
    candidate: ResponseCandidate,
    donors: list[DonorResponse],
    rng: random.Random,
    seed: int,
    row_index: int,
    corruption_type: str,
) -> dict[str, Any]:
    output = copy.deepcopy(record)
    source_id = str(record.get("id", f"row-{row_index}"))
    original = candidate_content(record, candidate)
    corrupted, actual_type, donor = corrupt_response(
        corruption_type,
        original,
        source_id,
        candidate.tool_names,
        donors,
        rng,
        candidate.line_index >= 0,
    )
    if actual_type != corruption_type:
        raise AssertionError(
            f"Requested {corruption_type}, generated {actual_type}"
        )

    tool_message = output["messages"][candidate.message_index]
    if candidate.line_index < 0:
        tool_message["content"] = corrupted
    else:
        lines = str(tool_message["content"]).splitlines()
        lines[candidate.line_index] = corrupted
        tool_message["content"] = "\n".join(lines)

    target_response = rng.choice(STOP_RESPONSES[actual_type])
    terminal_message = {
        "role": "assistant",
        "content": target_response,
        "functions": None,
        "function_calls": "null",
    }
    output["messages"] = output["messages"][: candidate.message_index + 1]
    output["messages"].append(terminal_message)
    output["source_id"] = source_id
    output["id"] = (
        f"{source_id}__corrupted__{actual_type}__"
        f"m{candidate.message_index}l{candidate.line_index}"
    )
    output["dataset_source"] = f"{record.get('dataset_source', 'dolci')}::{VERSION}"
    output.pop("qwen_token_length", None)
    output["corruption"] = {
        "is_corrupted": True,
        "version": VERSION,
        "type": actual_type,
        "message_index": candidate.message_index,
        "response_line_index": candidate.line_index,
        "tool_names": list(candidate.tool_names),
        "original_response": original,
        "corrupted_response": corrupted,
        "donor_source_id": donor.source_id if donor else "",
        "donor_tool_names": list(donor.tool_names) if donor else [],
        "target_response": target_response,
        "seed": seed,
    }
    return output


def validate_and_measure(
    records: list[dict[str, Any]],
    tokenizer: Any,
    args: argparse.Namespace,
) -> None:
    for batch_start in range(0, len(records), args.validation_batch_size):
        batch = records[batch_start : batch_start + args.validation_batch_size]
        texts: list[str] = []
        for offset, record in enumerate(batch):
            try:
                messages, tools = prepare_conversation(record, args.system_prompt)
                text = tokenizer.apply_chat_template(
                    messages,
                    tools=tools or None,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            except Exception as error:
                row = batch_start + offset
                raise RuntimeError(
                    f"Corrupted row {row} ({record.get('id')}) does not render"
                ) from error
            texts.append(text)
        tokenized = tokenizer(
            texts,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            return_length=True,
            verbose=False,
        )
        for offset, length in enumerate(tokenized["length"]):
            row = batch_start + offset
            measured = int(length)
            if measured > args.max_length:
                raise RuntimeError(
                    f"Corrupted row {row} ({records[row].get('id')}) has "
                    f"{measured} tokens, above {args.max_length}"
                )
            records[row]["qwen_token_length"] = measured


def measure_clean_record(
    record: dict[str, Any],
    tokenizer: Any,
    args: argparse.Namespace,
) -> int | None:
    try:
        messages, tools = prepare_conversation(record, args.system_prompt)
        text = tokenizer.apply_chat_template(
            messages,
            tools=tools or None,
            tokenize=False,
            add_generation_prompt=False,
        )
    except Exception:
        return None
    # Avoid spending minutes tokenizing the rare hundreds-of-thousands-token row.
    if len(text) > args.max_length * 16:
        return None
    length = int(
        tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
            return_length=True,
            verbose=False,
        )["length"][0]
    )
    return length if length <= args.max_length else None


def build_tool_response_base(
    input_records: list[dict[str, Any]],
    tokenizer: Any,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], int]:
    base: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row_index, record in enumerate(input_records):
        source_id = str(record.get("id", f"input-row-{row_index}"))
        if source_id in seen_ids or not response_candidates(record):
            continue
        existing_length = record.get("qwen_token_length")
        if existing_length is None:
            existing_length = measure_clean_record(record, tokenizer, args)
        if existing_length is None or int(existing_length) > args.max_length:
            continue
        clean = copy.deepcopy(record)
        clean["qwen_token_length"] = int(existing_length)
        base.append(clean)
        seen_ids.add(source_id)

    input_eligible_rows = len(base)
    if len(base) < args.samples_per_type:
        supplement = load_dataset(
            args.supplement_dataset,
            split=args.supplement_split,
        ).shuffle(seed=args.seed)
        for row_index, record in enumerate(supplement):
            source_id = str(record.get("id", f"supplement-row-{row_index}"))
            if source_id in seen_ids or not response_candidates(record):
                continue
            length = measure_clean_record(record, tokenizer, args)
            if length is None:
                continue
            clean = copy.deepcopy(record)
            clean["qwen_token_length"] = length
            base.append(clean)
            seen_ids.add(source_id)
            if len(base) == args.samples_per_type:
                break

    if len(base) < args.samples_per_type:
        raise RuntimeError(
            f"Only found {len(base):,} unique, renderable tool-response rows; "
            f"need {args.samples_per_type:,}"
        )
    if len(base) > args.samples_per_type:
        selection_rng = random.Random(args.seed)
        selection_rng.shuffle(base)
        base = base[: args.samples_per_type]
    return base, input_eligible_rows


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            )
    os.replace(temporary, path)
    return sha256_file(path)


def main() -> None:
    args = parse_args()
    input_records = read_jsonl(args.input)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    base, input_eligible_rows = build_tool_response_base(
        input_records, tokenizer, args
    )
    base_sha256 = write_jsonl(args.base_output, base)
    donors = build_donor_pool(base)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    output_summaries: dict[str, Any] = {}
    for corruption_type in args.error_types:
        corrupted: list[dict[str, Any]] = []
        for row_index, record in enumerate(base):
            source_id = str(record.get("id", f"row-{row_index}"))
            candidate_rng = stable_rng(args.seed, source_id, row_index)
            candidate = candidate_rng.choice(response_candidates(record))
            corruption_rng = stable_rng(
                args.seed, f"{source_id}:{corruption_type}", row_index
            )
            corrupted.append(
                create_corrupted_record(
                    record,
                    candidate,
                    donors,
                    corruption_rng,
                    args.seed,
                    row_index,
                    corruption_type,
                )
            )

        validate_and_measure(corrupted, tokenizer, args)
        output_path = args.output_dir / (
            f"dolci_tool_response_{corruption_type}_"
            f"{args.samples_per_type}_max{args.max_length}_seed{args.seed}.jsonl"
        )
        output_sha256 = write_jsonl(output_path, corrupted)
        lengths = [int(record["qwen_token_length"]) for record in corrupted]
        file_summary = {
            "corruption_type": corruption_type,
            "rows": len(corrupted),
            "min_tokens": min(lengths),
            "max_tokens": max(lengths),
            "template_validation_failures": 0,
            "output": str(output_path),
            "sha256": output_sha256,
        }
        output_path.with_suffix(output_path.suffix + ".summary.json").write_text(
            json.dumps(file_summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        output_summaries[corruption_type] = file_summary

    # Preserve summaries for previously generated types when regenerating only
    # a subset, such as after tightening one corruption strategy.
    for existing_type in CORRUPTION_TYPES:
        if existing_type in output_summaries:
            continue
        existing_path = args.output_dir / (
            f"dolci_tool_response_{existing_type}_"
            f"{args.samples_per_type}_max{args.max_length}_seed{args.seed}.jsonl"
            ".summary.json"
        )
        if existing_path.exists():
            output_summaries[existing_type] = json.loads(
                existing_path.read_text(encoding="utf-8")
            )

    summary = {
        "version": VERSION,
        "input": str(args.input),
        "input_sha256": sha256_file(args.input),
        "input_rows": len(input_records),
        "input_tool_response_rows": input_eligible_rows,
        "supplement_dataset": args.supplement_dataset,
        "base_rows": len(base),
        "base_output": str(args.base_output),
        "base_output_sha256": base_sha256,
        "rows_per_error_type": args.samples_per_type,
        "error_types": sorted(output_summaries),
        "seed": args.seed,
        "model": args.model,
        "max_length": args.max_length,
        "outputs": output_summaries,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

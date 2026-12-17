#!/usr/bin/env python3
"""Measure safe semantic-wrong-value coverage using executable local oracles."""

from __future__ import annotations

import argparse
import ipaddress
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from .corrupt_tool_responses import candidate_content, read_jsonl, response_candidates
from .dolci import parse_function_calls, parse_tools


MISSING = object()
Oracle = Callable[[dict[str, Any]], Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/dolci_tool_response_base_10k_max4096_seed42.jsonl"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/semantic_oracle_coverage/summary.json"),
    )
    parser.add_argument(
        "--verified-ids-output",
        type=Path,
        help="Optional JSON file containing the unique oracle-verified row IDs.",
    )
    return parser.parse_args()


def value(args: dict[str, Any], *names: str, position: int = 0) -> Any:
    folded = {str(key).casefold(): item for key, item in args.items()}
    for name in names:
        if name.casefold() in folded:
            return folded[name.casefold()]
    positional_key = f"arg{position}"
    if positional_key in args:
        return args[positional_key]
    values = list(args.values())
    if position < len(values):
        return values[position]
    raise KeyError(names[0] if names else positional_key)


def integer(args: dict[str, Any], *names: str, position: int = 0) -> int:
    return int(value(args, *names, position=position))


def number(args: dict[str, Any], *names: str, position: int = 0) -> float:
    return float(value(args, *names, position=position))


def sequence(args: dict[str, Any], *names: str, position: int = 0) -> list[Any]:
    result = value(args, *names, position=position)
    if not isinstance(result, (list, tuple)):
        raise TypeError("Expected a sequence")
    return list(result)


def is_prime_number(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    divisor = 3
    while divisor * divisor <= n:
        if n % divisor == 0:
            return False
        divisor += 2
    return True


def maximum_subarray(values: list[float]) -> float:
    best = current = values[0]
    for item in values[1:]:
        current = max(item, current + item)
        best = max(best, current)
    return best


def balanced_parentheses(text: str) -> bool:
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    for character in text:
        if character in "([{":
            stack.append(character)
        elif character in pairs:
            if not stack or stack.pop() != pairs[character]:
                return False
    return not stack


def flatten(value_to_flatten: list[Any]) -> list[Any]:
    output: list[Any] = []
    for item in value_to_flatten:
        if isinstance(item, list):
            output.extend(flatten(item))
        else:
            output.append(item)
    return output


def matrix_multiply(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    if not left or not right or len(left[0]) != len(right):
        raise ValueError("Incompatible matrix shapes")
    transposed = list(zip(*right, strict=True))
    return [
        [sum(a * b for a, b in zip(row, column, strict=True)) for column in transposed]
        for row in left
    ]


def build_oracles() -> dict[str, Oracle]:
    def binary_addition(args: dict[str, Any]) -> str:
        left = str(value(args, "a", "binary1", "num1", position=0))
        right = str(value(args, "b", "binary2", "num2", position=1))
        return format(int(left, 2) + int(right, 2), "b")

    def perfect_square(args: dict[str, Any]) -> bool:
        n = integer(args, "n", "number", "num")
        return n >= 0 and math.isqrt(n) ** 2 == n

    def power_of_two(args: dict[str, Any]) -> bool:
        n = integer(args, "n", "number", "num")
        return n > 0 and n & (n - 1) == 0

    def count_bits(args: dict[str, Any]) -> int:
        n = integer(args, "n", "number", "num")
        return n.bit_count()

    def leap_year(args: dict[str, Any]) -> bool:
        year = integer(args, "year")
        return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)

    def sort_numbers(args: dict[str, Any]) -> list[Any]:
        return sorted(sequence(args, "numbers", "nums", "array", "list"))

    def prime(args: dict[str, Any]) -> bool:
        return is_prime_number(integer(args, "n", "number", "num"))

    def n_largest(args: dict[str, Any]) -> list[Any]:
        values = sequence(args, "numbers", "nums", "array", "list")
        count = integer(args, "n", "k", position=1)
        return sorted(values, reverse=True)[:count]

    def triangle_area(args: dict[str, Any]) -> float:
        return number(args, "base", position=0) * number(
            args, "height", position=1
        ) / 2

    def final_velocity(args: dict[str, Any]) -> float:
        initial = number(args, "initial_velocity", "u", "v0", position=0)
        acceleration = number(args, "acceleration", "a", position=1)
        elapsed = number(args, "time", "t", position=2)
        return initial + acceleration * elapsed

    def lcm(args: dict[str, Any]) -> int:
        return math.lcm(
            integer(args, "a", "num1", position=0),
            integer(args, "b", "num2", position=1),
        )

    def reverse_string(args: dict[str, Any]) -> str:
        return str(value(args, "text", "string", "s"))[::-1]

    def valid_parentheses(args: dict[str, Any]) -> bool:
        return balanced_parentheses(str(value(args, "text", "string", "s")))

    def reverse_words(args: dict[str, Any]) -> str:
        text = str(value(args, "text", "sentence", "string", "s"))
        return " ".join(reversed(text.split()))

    def factorial(args: dict[str, Any]) -> int:
        return math.factorial(integer(args, "n", "number", "num"))

    def average(args: dict[str, Any]) -> float:
        return statistics.fmean(sequence(args, "numbers", "values", "data"))

    def merge_dictionaries(args: dict[str, Any]) -> dict[str, Any]:
        left = value(args, "dict1", "dictionary1", "first", position=0)
        right = value(args, "dict2", "dictionary2", "second", position=1)
        if not isinstance(left, dict) or not isinstance(right, dict):
            raise TypeError("Expected dictionaries")
        return {**left, **right}

    def first_non_repeating(args: dict[str, Any]) -> str | None:
        text = str(value(args, "text", "string", "s"))
        counts = Counter(text)
        return next((character for character in text if counts[character] == 1), None)

    def anagram(args: dict[str, Any]) -> bool:
        left = str(value(args, "str1", "string1", "word1", position=0))
        right = str(value(args, "str2", "string2", "word2", position=1))
        normalize = lambda text: sorted(character.casefold() for character in text if character.isalnum())
        return normalize(left) == normalize(right)

    def gcd(args: dict[str, Any]) -> int:
        return math.gcd(
            integer(args, "a", "num1", position=0),
            integer(args, "b", "num2", position=1),
        )

    def count_occurrences(args: dict[str, Any]) -> int:
        values = sequence(args, "array", "list", "items", "numbers")
        target = value(args, "target", "value", "element", position=1)
        return values.count(target)

    def median(args: dict[str, Any]) -> float:
        return statistics.median(sequence(args, "numbers", "values", "data"))

    def binary_search(args: dict[str, Any]) -> int:
        values = sequence(args, "array", "list", "numbers", "arr")
        target = value(args, "target", "value", "element", position=1)
        try:
            return values.index(target)
        except ValueError:
            return -1

    def armstrong(args: dict[str, Any]) -> bool:
        n = integer(args, "n", "number", "num")
        digits = str(abs(n))
        return n >= 0 and sum(int(digit) ** len(digits) for digit in digits) == n

    def permutation_count(args: dict[str, Any]) -> int:
        n = integer(args, "n", position=0)
        r = integer(args, "r", position=1)
        return math.perm(n, r)

    def circle_area(args: dict[str, Any]) -> float:
        radius = number(args, "radius", "r")
        return math.pi * radius * radius

    def palindrome(args: dict[str, Any]) -> bool:
        text = "".join(
            character.casefold()
            for character in str(value(args, "text", "string", "s"))
            if character.isalnum()
        )
        return text == text[::-1]

    def flatten_list(args: dict[str, Any]) -> list[Any]:
        return flatten(sequence(args, "nested_list", "list", "array", "items"))

    def missing_number(args: dict[str, Any]) -> int:
        values = sequence(args, "numbers", "array", "list", "nums")
        n = len(values) + 1
        return n * (n + 1) // 2 - sum(values)

    def duplicate_number(args: dict[str, Any]) -> Any:
        values = sequence(args, "numbers", "array", "list", "nums")
        seen: set[Any] = set()
        for item in values:
            if item in seen:
                return item
            seen.add(item)
        return None

    def vowels(args: dict[str, Any]) -> int:
        text = str(value(args, "text", "string", "s"))
        return sum(character.casefold() in "aeiou" for character in text)

    def multiply_matrices(args: dict[str, Any]) -> list[list[float]]:
        left = sequence(args, "matrix1", "a", position=0)
        right = sequence(args, "matrix2", "b", position=1)
        return matrix_multiply(left, right)

    def remove_duplicates(args: dict[str, Any]) -> list[Any]:
        values = sequence(args, "items", "array", "list", "numbers")
        return list(dict.fromkeys(values))

    def max_subarray(args: dict[str, Any]) -> float:
        values = [float(item) for item in sequence(args, "numbers", "array", "list", "nums")]
        return maximum_subarray(values)

    def kth_smallest(args: dict[str, Any]) -> Any:
        values = sequence(args, "numbers", "array", "list", "nums")
        k = integer(args, "k", position=1)
        return sorted(values)[k - 1]

    def pairs_with_sum(args: dict[str, Any]) -> list[list[Any]]:
        values = sequence(args, "numbers", "array", "list", "nums")
        target = number(args, "target", "sum", position=1)
        pairs: list[list[Any]] = []
        for index, left in enumerate(values):
            for right in values[index + 1 :]:
                if math.isclose(float(left) + float(right), target):
                    pairs.append([left, right])
        return pairs

    return {
        "binary_addition": binary_addition,
        "is_perfect_square": perfect_square,
        "is_power_of_two": power_of_two,
        "count_bits": count_bits,
        "is_leap_year": leap_year,
        "sort_numbers": sort_numbers,
        "is_prime": prime,
        "find_n_largest_numbers": n_largest,
        "triangle_area": triangle_area,
        "final_velocity": final_velocity,
        "least_common_multiple": lcm,
        "reverse_string": reverse_string,
        "is_valid_parentheses": valid_parentheses,
        "reverse_words": reverse_words,
        "factorial": factorial,
        "calculate_factorial": factorial,
        "average": average,
        "merge_dictionaries": merge_dictionaries,
        "find_first_non_repeating_char": first_non_repeating,
        "is_anagram": anagram,
        "greatest_common_divisor": gcd,
        "count_occurrences": count_occurrences,
        "calculate_median": median,
        "binary_search": binary_search,
        "is_armstrong_number": armstrong,
        "permutation_count": permutation_count,
        "circle_area": circle_area,
        "is_palindrome": palindrome,
        "is_valid_palindrome": palindrome,
        "flatten_list": flatten_list,
        "find_missing_number": missing_number,
        "find_duplicate_number": duplicate_number,
        "count_vowels": vowels,
        "matrix_multiply": multiply_matrices,
        "remove_duplicates": remove_duplicates,
        "find_max_subarray_sum": max_subarray,
        "find_kth_smallest_number": kth_smallest,
        "find_pairs_with_sum": pairs_with_sum,
    }


def has_scalar(value_to_check: Any) -> bool:
    if isinstance(value_to_check, dict):
        return any(has_scalar(item) for item in value_to_check.values())
    if isinstance(value_to_check, list):
        return any(has_scalar(item) for item in value_to_check)
    return value_to_check is not None and isinstance(
        value_to_check, (str, int, float, bool)
    )


def equivalent(actual: Any, expected: Any) -> bool:
    if isinstance(expected, bool):
        if isinstance(actual, str):
            return actual.casefold() == str(expected).casefold()
        return actual is expected
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        try:
            return math.isclose(float(actual), float(expected), rel_tol=1e-6, abs_tol=1e-8)
        except (TypeError, ValueError):
            return False
    if isinstance(expected, str):
        return str(actual).casefold() == expected.casefold()
    if isinstance(expected, list) and isinstance(actual, list):
        return len(actual) == len(expected) and all(
            equivalent(left, right) for left, right in zip(actual, expected, strict=True)
        )
    if isinstance(expected, dict) and isinstance(actual, dict):
        return actual.keys() == expected.keys() and all(
            equivalent(actual[key], expected[key]) for key in expected
        )
    return actual == expected


def contains_expected(response: Any, expected: Any) -> bool:
    if equivalent(response, expected):
        return True
    if isinstance(response, dict):
        return any(contains_expected(item, expected) for item in response.values())
    if isinstance(response, list):
        return any(contains_expected(item, expected) for item in response)
    return False


def tools_for_record(record: dict[str, Any]) -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = []
    for message in record["messages"]:
        if message.get("functions"):
            tools.extend(parse_tools(message["functions"]))
    return tools


def main() -> None:
    args = parse_args()
    records = read_jsonl(args.input)
    oracles = build_oracles()
    mechanically_mutable_rows = 0
    supported_name_rows = 0
    verified_rows = 0
    verified_single_call_rows = 0
    mechanically_mutable_units = 0
    supported_name_units = 0
    verified_units = 0
    verified_families: Counter[str] = Counter()
    rejection_reasons: Counter[str] = Counter()
    verified_row_ids: list[str] = []

    for record_index, record in enumerate(records):
        row_mechanical = False
        row_supported = False
        row_verified = False
        row_verified_single = False
        try:
            tools = tools_for_record(record)
        except Exception:
            rejection_reasons["tool_schema_parse_error"] += 1
            continue

        messages = record["messages"]
        for candidate in response_candidates(record):
            next_index = candidate.message_index + 1
            if (
                next_index >= len(messages)
                or messages[next_index].get("role") != "assistant"
                or not messages[next_index].get("content")
            ):
                rejection_reasons["no_following_assistant_answer"] += 1
                continue
            try:
                response = json.loads(candidate_content(record, candidate))
            except (json.JSONDecodeError, TypeError):
                rejection_reasons["non_json_response"] += 1
                continue
            if not has_scalar(response):
                rejection_reasons["no_scalar_value"] += 1
                continue
            row_mechanical = True
            mechanically_mutable_units += 1

            previous = messages[candidate.message_index - 1]
            raw_calls = previous.get("function_calls") or previous.get("tool_calls")
            try:
                calls = parse_function_calls(str(raw_calls), tools)
            except Exception:
                rejection_reasons["call_parse_error"] += 1
                continue
            if candidate.line_index >= 0 and candidate.line_index < len(calls):
                call = calls[candidate.line_index]
            elif len(calls) == 1:
                call = calls[0]
            else:
                rejection_reasons["call_response_alignment_error"] += 1
                continue
            function = call["function"]
            full_name = str(function["name"])
            family = full_name.rsplit(".", 1)[-1]
            oracle = oracles.get(family)
            if oracle is None:
                rejection_reasons["unsupported_function"] += 1
                continue
            row_supported = True
            supported_name_units += 1
            try:
                expected = oracle(function["arguments"])
            except Exception:
                rejection_reasons["oracle_argument_or_domain_error"] += 1
                continue
            if not contains_expected(response, expected):
                rejection_reasons["clean_response_did_not_match_oracle"] += 1
                continue
            row_verified = True
            verified_units += 1
            verified_families[family] += 1
            if len(calls) == 1:
                row_verified_single = True

        mechanically_mutable_rows += int(row_mechanical)
        supported_name_rows += int(row_supported)
        verified_rows += int(row_verified)
        verified_single_call_rows += int(row_verified_single)
        if row_verified:
            verified_row_ids.append(str(record.get("id", f"row-{record_index}")))

    summary = {
        "input": str(args.input),
        "rows": len(records),
        "oracle_families_implemented": len(oracles),
        "mechanically_mutable_rows": mechanically_mutable_rows,
        "mechanically_mutable_units": mechanically_mutable_units,
        "supported_name_rows": supported_name_rows,
        "supported_name_units": supported_name_units,
        "oracle_verified_rows": verified_rows,
        "oracle_verified_percent": 100 * verified_rows / len(records),
        "oracle_verified_single_call_rows": verified_single_call_rows,
        "oracle_verified_units": verified_units,
        "verified_family_counts": dict(verified_families.most_common()),
        "rejection_reasons": dict(rejection_reasons.most_common()),
        "interpretation": (
            "oracle_verified_rows is a conservative lower bound: the call was parsed, "
            "a local deterministic oracle ran, and its answer matched the clean tool response."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.verified_ids_output is not None:
        args.verified_ids_output.parent.mkdir(parents=True, exist_ok=True)
        args.verified_ids_output.write_text(
            json.dumps(sorted(set(verified_row_ids)), indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

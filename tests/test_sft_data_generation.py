import importlib
import json

import pytest

from tool_deference.training.data_generation.dolci import (
    parse_function_calls,
    prepare_conversation,
)


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "math.add",
            "description": "Add two integers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "left": {"type": "integer"},
                    "right": {"type": "integer"},
                },
            },
        },
    }
]


def test_parse_function_calls_preserves_name_and_argument_types():
    calls = parse_function_calls("math.add(2, right=3)", TOOLS)

    assert calls == [
        {
            "type": "function",
            "function": {
                "name": "math.add",
                "arguments": {"left": 2, "right": 3},
            },
        }
    ]


def test_prepare_conversation_converts_dolci_tool_exchange():
    record = {
        "messages": [
            {"role": "system", "content": "old", "functions": json.dumps(TOOLS)},
            {"role": "user", "content": "What is two plus three?"},
            {
                "role": "assistant",
                "content": None,
                "function_calls": "math.add(2, right=3)",
            },
            {"role": "environment", "content": '{"result": 5}'},
            {"role": "assistant", "content": "The answer is 5."},
        ]
    }

    messages, tools = prepare_conversation(record, "replacement system prompt")

    assert tools == TOOLS
    assert messages[0] == {"role": "system", "content": "replacement system prompt"}
    assert messages[2]["tool_calls"][0]["function"]["arguments"] == {
        "left": 2,
        "right": 3,
    }
    assert messages[3] == {"role": "tool", "content": '{"result": 5}'}
    assert messages[-1] == {"role": "assistant", "content": "The answer is 5."}


def test_prepare_conversation_aligns_multicall_response_lines():
    record = {
        "messages": [
            {"role": "system", "functions": json.dumps(TOOLS)},
            {
                "role": "assistant",
                "function_calls": "math.add(1, 2)\nmath.add(3, 4)",
            },
            {"role": "environment", "content": '{"result": 3}\n{"result": 7}'},
        ]
    }

    messages, _ = prepare_conversation(record, "system")

    assert [message["content"] for message in messages if message["role"] == "tool"] == [
        '{"result": 3}',
        '{"result": 7}',
    ]


def test_all_pipeline_modules_import_with_sft_data_extra():
    pytest.importorskip("datasets")
    pytest.importorskip("transformers")
    pytest.importorskip("dotenv")

    modules = (
        "filter_dataset",
        "corrupt_tool_responses",
        "analyze_semantic_oracle_coverage",
        "generate_web_search_corruptions",
        "build_mixed_corruption_dataset",
    )
    for module in modules:
        imported = importlib.import_module(
            f"tool_deference.training.data_generation.{module}"
        )
        assert callable(imported.main)

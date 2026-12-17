import re
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODEL_CONFIG_DIR = ROOT / "training/configs/models"
ACCELERATE_CONFIG_DIR = ROOT / "training/configs/accelerate"
TRAINER = ROOT / "src/tool_deference/training/train_sft.py"

MODELS = {
    "qwen2.5-0.5b": ("Qwen/Qwen2.5-0.5B-Instruct", 1),
    "qwen2.5-1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", 1),
    "qwen2.5-7b": ("Qwen/Qwen2.5-7B-Instruct", 2),
    "qwen2.5-14b": ("Qwen/Qwen2.5-14B-Instruct", 2),
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B", 1),
    "qwen3-1.7b": ("Qwen/Qwen3-1.7B", 1),
    "qwen3-4b": ("Qwen/Qwen3-4B", 1),
    "qwen3-8b": ("Qwen/Qwen3-8B", 2),
    "qwen3-14b": ("Qwen/Qwen3-14B", 2),
}


def parse_scalar(value: str):
    folded = value.casefold()
    if folded in {"true", "false"}:
        return folded == "true"
    if re.fullmatch(r"[+-]?\d+", value):
        return int(value)
    if re.fullmatch(r"[+-]?(?:\d+\.\d*|\d*\.\d+)", value):
        return float(value)
    return value


def read_flat_yaml(path: Path) -> dict[str, object]:
    """Read these deliberately flat model configs without a YAML dependency."""
    config: dict[str, object] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        config[key.strip()] = parse_scalar(value.strip())
    return config


def test_exact_clean_augmented_config_matrix():
    expected = {
        f"{model}-{condition}.yaml"
        for model in MODELS
        for condition in ("clean", "augmented")
    }
    assert {path.name for path in MODEL_CONFIG_DIR.glob("*.yaml")} == expected


@pytest.mark.parametrize("model", sorted(MODELS))
@pytest.mark.parametrize("condition", ("clean", "augmented"))
def test_final_training_hyperparameters(model: str, condition: str):
    model_name, processes = MODELS[model]
    path = MODEL_CONFIG_DIR / f"{model}-{condition}.yaml"
    config = read_flat_yaml(path)

    assert config["model_name_or_path"] == model_name
    assert config["max_length"] == 4096
    assert config["filter_max_length"] == 4096
    assert config["preprocessing_num_proc"] == 16
    assert config["packing"] is False
    assert config["attn_implementation"] == "flash_attention_2"
    assert config["use_lora"] is False
    assert config["per_device_train_batch_size"] == 1
    assert config["per_device_eval_batch_size"] == 1
    assert config["gradient_accumulation_steps"] == 16 // processes
    assert config["per_device_train_batch_size"] * processes * config[
        "gradient_accumulation_steps"
    ] == 16
    assert config["num_train_epochs"] == 1
    assert config["learning_rate"] == pytest.approx(1e-5)
    assert config["lr_scheduler_type"] == "cosine"
    assert config["warmup_steps"] == pytest.approx(0.03)
    assert config["weight_decay"] == pytest.approx(0.1)
    assert config["logging_steps"] == 5
    assert config["save_steps"] == 100
    assert config["save_total_limit"] == 2
    assert config["seed"] == 42
    assert config["report_to"] == "wandb"
    assert config["wandb_project"] == "tool-error-ft"
    assert config["bf16"] is True
    assert config["gradient_checkpointing"] is (processes == 1)

    dataset = str(config["dataset_name"])
    if condition == "augmented":
        assert dataset.endswith("dolci_tool_response_mixed_10k_1608_corrupted_seed42.jsonl")
    elif model == "qwen2.5-7b":
        assert dataset.endswith("dolci_tool_use_filtered_10k_max4096.jsonl")
    else:
        assert dataset.endswith("dolci_tool_response_base_10k_max4096_seed42.jsonl")

    for key in ("output_dir", "run_name"):
        value = str(config[key])
        assert condition in value
        assert not re.search(r"retry|20\d{6}|h200|fsdp", value, re.IGNORECASE)


def test_accelerate_configs_match_final_parallelism():
    single = (ACCELERATE_CONFIG_DIR / "accelerate_single_gpu.yaml").read_text()
    qwen2 = (ACCELERATE_CONFIG_DIR / "accelerate_fsdp_qwen2.yaml").read_text()
    qwen3 = (ACCELERATE_CONFIG_DIR / "accelerate_fsdp_qwen3.yaml").read_text()

    assert 'distributed_type: "NO"' in single
    assert "num_processes: 1" in single
    for config, layer in (
        (qwen2, "Qwen2DecoderLayer"),
        (qwen3, "Qwen3DecoderLayer"),
    ):
        assert "distributed_type: FSDP" in config
        assert "fsdp_version: 2" in config
        assert "fsdp_activation_checkpointing: true" in config
        assert "fsdp_state_dict_type: SHARDED_STATE_DICT" in config
        assert f"fsdp_transformer_layer_cls_to_wrap: {layer}" in config
        assert "mixed_precision: bf16" in config
        assert "num_processes: 2" in config


def test_trainer_is_portable_and_saves_consolidated_final_model():
    source = TRAINER.read_text(encoding="utf-8")
    compile(source, str(TRAINER), "exec")

    assert "/NS/" not in source
    assert "final_model_step_" in source
    assert 'set_state_dict_type("FULL_STATE_DICT")' in source
    assert "tokenizer.save_pretrained(final_model_dir)" in source
    assert "from tool_deference.training.data_generation.dolci" in source

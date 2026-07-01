import json
from pathlib import Path

import torch

from src.core.config import Config


config_key_map = {
    "vocab_size": "vocab_size",
    "hidden_size": "hidden_size",
    "intermediate_size": "intermediate_size",
    "num_hidden_layers": "num_hidden_layers",
    "num_attention_heads": "num_attention_heads",
    "num_key_value_heads": "num_key_value_heads",
    "head_dim": "head_dim",
    "attention_bias": "attention_bias",
    "model_type": "model_type",
    "rms_norm_eps": "rms_norm_eps",
    "rope_theta": "rope_theta",
    "max_position_embeddings": "max_position_embeddings",
    "tie_word_embeddings": "tie_word_embeddings",
    "sliding_window": "sliding_window",
    "use_sliding_window": "use_sliding_window",
}


def load_config(model_dir: str) -> Config:
    config = Config()
    config_path = Path(model_dir) / "config.json"

    if config_path.exists():
        with open(config_path) as file:
            config_data = json.load(file)
        for source_key, target_key in config_key_map.items():
            if source_key in config_data:
                setattr(config, target_key, config_data[source_key])
        if "head_dim" not in config_data:
            config.head_dim = config.hidden_size // config.num_attention_heads
        config.use_qk_norm = config.model_type == "qwen3"

    return config


def find_checkpoint_files(model_dir: str) -> list[Path]:
    model_path = Path(model_dir)
    checkpoint_files = (
        sorted(model_path.glob("model-*.safetensors"))
        or sorted(model_path.glob("model.safetensors"))
        or sorted(model_path.glob("model-*.bin"))
        or sorted(model_path.glob("pytorch_model-*.bin"))
        or sorted(model_path.glob("pytorch_model.bin"))
    )

    if not checkpoint_files:
        raise FileNotFoundError(
            f"No weight files found in {model_dir}.\n"
            "Download a Hugging Face checkpoint into a local model directory."
        )

    return checkpoint_files


def load_state_dict(model_dir: str, device: str) -> dict:
    state_dict = {}

    for checkpoint_file in find_checkpoint_files(model_dir):
        print(f"  Loading {checkpoint_file.name} ...")
        if checkpoint_file.suffix == ".safetensors":
            from safetensors.torch import load_file

            shard_state = load_file(str(checkpoint_file), device=device)
        else:
            shard_state = torch.load(str(checkpoint_file), map_location=device, weights_only=True)
        state_dict.update(shard_state)

    return state_dict


def remap_state_dict(state_dict: dict, dtype: torch.dtype) -> dict:
    remapped_state_dict = {}
    for key, value in state_dict.items():
        new_key = key
        new_key = new_key.replace("model.embed_tokens.", "model.embed_tokens.")
        new_key = new_key.replace("model.norm.", "model.norm.")
        new_key = new_key.replace("model.layers.", "model.layers.")
        new_key = new_key.replace(".self_attn.", ".attention.")
        new_key = new_key.replace(".input_layernorm.", ".input_layer_norm.")
        new_key = new_key.replace(".post_attention_layernorm.", ".post_attention_layer_norm.")
        remapped_state_dict[new_key] = value.to(dtype)
    return remapped_state_dict


def load_pretrained_model(model_class, model_dir: str, dtype: torch.dtype, device: str):
    config = load_config(model_dir)
    print(
        f"Config: {config.num_hidden_layers} layers, "
        f"hidden={config.hidden_size}, "
        f"heads={config.num_attention_heads}/{config.num_key_value_heads}"
    )

    model = model_class(config)
    model = model.to(dtype)

    state_dict = load_state_dict(model_dir, device)
    remapped_state_dict = remap_state_dict(state_dict, dtype)

    missing_keys, unexpected_keys = model.load_state_dict(remapped_state_dict, strict=False)
    missing_keys = [key for key in missing_keys if "lm_head" not in key]

    if missing_keys:
        print(f"  Warning: missing keys: {missing_keys[:10]}")
    if unexpected_keys:
        print(f"  Warning: unexpected keys: {unexpected_keys[:10]}")

    model = model.to(device)
    model.eval()
    print("  Weights loaded successfully.")
    return model


def inspect_checkpoint(model_dir: str):
    checkpoint_path = Path(model_dir)
    total_params = 0
    total_bytes = 0

    checkpoint_files = (
        sorted(checkpoint_path.glob("model-*.safetensors"))
        or sorted(checkpoint_path.glob("model.safetensors"))
        or sorted(checkpoint_path.glob("pytorch_model-*.bin"))
        or sorted(checkpoint_path.glob("pytorch_model.bin"))
    )

    for checkpoint_file in checkpoint_files:
        print(f"\n=== {checkpoint_file.name} ===")
        if checkpoint_file.suffix == ".safetensors":
            from safetensors.torch import load_file

            state_dict = load_file(str(checkpoint_file))
        else:
            state_dict = torch.load(str(checkpoint_file), map_location="cpu", weights_only=True)

        for name, tensor in state_dict.items():
            num_params = tensor.numel()
            size_mb = num_params * tensor.element_size() / 1_048_576
            total_params += num_params
            total_bytes += num_params * tensor.element_size()
            print(
                f"  {name:<60s}  {str(tuple(tensor.shape)):<25s}  "
                f"{str(tensor.dtype):<15s}  {size_mb:6.1f} MB"
            )

    print(f"\nTotal parameters : {total_params:,}")
    print(f"Total size       : {total_bytes / 1_048_576:.1f} MB")

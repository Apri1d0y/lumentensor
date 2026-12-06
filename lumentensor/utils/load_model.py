import contextlib
import json
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open

from lumentensor.config import Config
from lumentensor.model.qwen3 import Qwen3CausalLM


def load_model(config: Config, dtype: torch.dtype, device: torch.device):
    hf_config = config.hf_config
    hf_config.max_position_embeddings = min(config.context_len, hf_config.max_position_embeddings)

    with _init_context(device, dtype):
        model = Qwen3CausalLM(hf_config)

    _load_weight(_extract_safetensors(config.model_path), model)
    return model.eval()


@contextlib.contextmanager
def _init_context(device: torch.device, dtype: torch.dtype):
    previous = torch.get_default_dtype()
    linear, embedding = nn.Linear.reset_parameters, nn.Embedding.reset_parameters
    torch.set_default_dtype(dtype)
    nn.Linear.reset_parameters = nn.Embedding.reset_parameters = lambda self: None

    try:
        with torch.device(device):
            yield
    finally:
        torch.set_default_dtype(previous)
        nn.Linear.reset_parameters, nn.Embedding.reset_parameters = linear, embedding


def _extract_safetensors(directory):
    directory = Path(directory)
    index_file = directory / "model.safetensors.index.json"

    files = [
        directory / name
        for name in sorted(set(json.loads(index_file.read_text())["weight_map"].values()))
    ] if index_file.exists() else sorted(directory.glob("*.safetensors"))

    if not files:
        raise FileNotFoundError("no safetensors file in the directory!")
    for file in files:
        with safe_open(file, framework="pt", device="cpu") as f:
            for name in f.keys():
                yield name, f.get_tensor(name)


@torch.no_grad()
def _load_weight(weights, model):
    parameters = dict(model.named_parameters())
    loaded, shards = set(), {}

    attn = model.model.layers[0].self_attn
    qkv_slices = {
        "q_proj": (0, attn.q_size),
        "k_proj": (attn.q_size, attn.kv_size),
        "v_proj": (attn.q_size + attn.kv_size, attn.kv_size)
    }
    mlp = model.model.layers[0].mlp
    gate_up_slices = {
        "gate_proj": (0, mlp.gate_up_size),
        "up_proj": (mlp.gate_up_size, mlp.gate_up_size)
    }

    for name, weight in weights:
        stem, _, field = name.rpartition(".")
        parent, _, projection = stem.rpartition(".")
        target = name
        if projection in qkv_slices:
            target = f"{parent}.qkv_proj.{field}"
            offset, size = qkv_slices[projection]
            parameter = parameters[target][offset:offset + size]
            shards.setdefault(target, set()).add(projection)
        elif projection in gate_up_slices:
            target = f"{parent}.gate_up_proj.{field}"
            offset, size = gate_up_slices[projection]
            parameter = parameters[target][offset:offset + size]
            shards.setdefault(target, set()).add(projection)
        elif name in parameters:
            parameter = parameters[name]
        else:
            continue

        if parameter.shape != weight.shape:
            raise ValueError(f"Wrong checkpoint shape for {name}")
        parameter.copy_(weight)
        if projection not in qkv_slices and projection not in gate_up_slices:
            loaded.add(target)

    loaded.update([name for name, seen in shards.items() if len(seen) == 3 or len(seen) == 2])
    missing = parameters.keys() - loaded
    if missing:
        raise ValueError(f"Missing checkpoint weights: {sorted(missing)}")

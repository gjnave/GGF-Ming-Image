from __future__ import annotations

import contextlib

import torch
from torch import nn
from torch.nn import functional as F

from .dequant import dequantize
from .gguf_loader import PackedWeight


class QuantLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight_packed: PackedWeight | None = None
        self.bias_packed: PackedWeight | None = None
        self.bias_value: torch.Tensor | None = None

    def set_weight(self, value: PackedWeight) -> None:
        self.weight_packed = value

    def set_bias(self, value: PackedWeight) -> None:
        self.bias_packed = value

    @property
    def weight(self) -> torch.Tensor:
        """Expose the logical compute dtype expected by nn.Linear consumers."""
        if self.weight_packed is None:
            raise RuntimeError("QuantLinear weight was not loaded")
        return torch.empty(0, dtype=torch.bfloat16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight_packed is None:
            raise RuntimeError("QuantLinear weight was not loaded")
        weight = dequantize(
            self.weight_packed.data,
            self.weight_packed.qtype,
            self.weight_packed.shape,
            device=x.device,
            dtype=x.dtype,
        )
        bias = self.bias_value
        if self.bias_packed is not None:
            bias = dequantize(
                self.bias_packed.data,
                self.bias_packed.qtype,
                self.bias_packed.shape,
                device=x.device,
                dtype=x.dtype,
            )
        elif bias is not None:
            bias = bias.to(device=x.device, dtype=x.dtype)
        return F.linear(x, weight, bias)


class QuantEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight_packed: PackedWeight | None = None

    def set_weight(self, value: PackedWeight) -> None:
        self.weight_packed = value

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if self.weight_packed is None:
            raise RuntimeError("QuantEmbedding weight was not loaded")
        weight = dequantize(
            self.weight_packed.data,
            self.weight_packed.qtype,
            self.weight_packed.shape,
            device=token_ids.device,
            dtype=torch.bfloat16,
        )
        return F.embedding(token_ids, weight)


class QuantExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight_packed: PackedWeight | None = None

    def set_weight(self, value: PackedWeight) -> None:
        self.weight_packed = value

    @contextlib.contextmanager
    def materialized(self, x: torch.Tensor):
        if self.weight_packed is None:
            raise RuntimeError("MoE expert bank was not loaded")
        weight = dequantize(
            self.weight_packed.data,
            self.weight_packed.qtype,
            self.weight_packed.shape,
            device=x.device,
            dtype=x.dtype,
        )
        yield weight
        del weight


def stage_packed_weights(module: nn.Module, device: torch.device) -> None:
    for child in module.modules():
        for attribute in ("weight_packed", "bias_packed"):
            value = getattr(child, attribute, None)
            if isinstance(value, PackedWeight):
                value.stage(device)


def replace_linear_modules(module: nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            replacement = QuantLinear(child.in_features, child.out_features, child.bias is not None)
            setattr(module, name, replacement)
        else:
            replace_linear_modules(child)


def resolve_module(root: nn.Module, path: str):
    target = root
    for part in path.split(".") if path else []:
        target = target[int(part)] if part.isdigit() else getattr(target, part)
    return target


def assign_gguf_weights(model: nn.Module, tensors: dict[str, PackedWeight], *, ignored_prefixes=()) -> tuple[list[str], list[str]]:
    loaded = []
    ignored = []
    for key, packed in tensors.items():
        if any(key.startswith(prefix) for prefix in ignored_prefixes):
            ignored.append(key)
            continue
        if "." not in key:
            module_path, slot = "", key
        else:
            module_path, slot = key.rsplit(".", 1)
        try:
            target = resolve_module(model, module_path)
        except (AttributeError, IndexError, KeyError):
            ignored.append(key)
            continue

        if isinstance(target, (QuantLinear, QuantEmbedding, QuantExperts)):
            if slot == "weight":
                target.set_weight(packed)
            elif slot == "bias" and isinstance(target, QuantLinear):
                target.set_bias(packed)
            else:
                ignored.append(key)
                continue
            loaded.append(key)
            continue

        if slot not in target._parameters:
            ignored.append(key)
            continue
        current = target._parameters[slot]
        dtype = current.dtype if current is not None and current.dtype != torch.float32 else torch.float32
        value = dequantize(packed.data, packed.qtype, packed.shape, device=torch.device("cpu"), dtype=dtype)
        target._parameters[slot] = nn.Parameter(value, requires_grad=False)
        loaded.append(key)
    return loaded, ignored


def assert_no_meta_parameters(model: nn.Module) -> None:
    missing = [name for name, value in model.named_parameters() if value.is_meta]
    if missing:
        raise RuntimeError(f"Model has unloaded parameters: {missing[:12]}")

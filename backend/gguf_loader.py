from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import warnings

import gguf
import torch


@dataclass
class PackedWeight:
    name: str
    data: torch.Tensor
    qtype: object
    shape: torch.Size

    @property
    def nbytes(self) -> int:
        return self.data.numel() * self.data.element_size()

    def stage(self, device: torch.device) -> None:
        if self.data.device != device:
            self.data = self.data.to(device, non_blocking=True)


class GGUFState:
    def __init__(self, path: Path, reader, tensors: dict[str, PackedWeight], metadata: dict):
        self.path = path
        self.reader = reader
        self.tensors = tensors
        self.metadata = metadata

    def pop(self, key: str) -> PackedWeight:
        return self.tensors.pop(key)


def _original_shape(reader, tensor) -> torch.Size:
    field = reader.get_field(f"comfy.gguf.orig_shape.{tensor.name}")
    if field is not None:
        return torch.Size(int(field.parts[index][0]) for index in field.data)
    return torch.Size(int(value) for value in reversed(tensor.shape))


def _metadata(reader) -> dict:
    result = {}
    for name in reader.fields:
        try:
            field = reader.get_field(name)
            if len(field.types) != 1:
                continue
            value = field.parts[field.data[-1]]
            if field.types[0] == gguf.GGUFValueType.STRING:
                result[name] = bytes(value).decode("utf-8")
            elif field.types[0] == gguf.GGUFValueType.BOOL:
                result[name] = bool(value)
            elif field.types[0] in (gguf.GGUFValueType.INT32, gguf.GGUFValueType.UINT32):
                result[name] = int(value)
            elif field.types[0] == gguf.GGUFValueType.F32:
                result[name] = float(value)
        except Exception:
            continue
    return result


def load_gguf(path: str | Path) -> GGUFState:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    reader = gguf.GGUFReader(str(path))
    tensors = {}
    counts = {}
    for tensor in reader.tensors:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            data = torch.from_numpy(tensor.data)
        tensors[tensor.name] = PackedWeight(
            name=tensor.name,
            data=data,
            qtype=tensor.tensor_type,
            shape=_original_shape(reader, tensor),
        )
        label = getattr(tensor.tensor_type, "name", str(tensor.tensor_type))
        counts[label] = counts.get(label, 0) + 1
    logging.info("Loaded GGUF index %s: %s", path.name, counts)
    return GGUFState(path, reader, tensors, _metadata(reader))


def tokenizer_json_bytes(weight: PackedWeight) -> bytes:
    data = weight.data.detach().cpu().reshape(-1)
    # RebelAI stores tokenizer JSON as one F32 scalar per original byte.  It is
    # intentionally not a quantized model weight, so reconstruct the byte
    # values rather than serializing the IEEE-754 representation.
    if data.is_floating_point():
        data = data.round().clamp(0, 255).to(torch.uint8)
    raw = data.contiguous().numpy().tobytes()
    return raw.rstrip(b"\x00")

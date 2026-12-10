"""Torch GGUF dequantizers derived from ComfyUI-GGUF (Apache-2.0)."""

from __future__ import annotations

import gguf
import torch


DIRECT_TYPES = {
    gguf.GGMLQuantizationType.F32,
    gguf.GGMLQuantizationType.F16,
}
QK_K = 256
K_SCALE_SIZE = 12


def _split(blocks, *sizes):
    return torch.split(blocks, list(sizes) + [blocks.shape[1] - sum(sizes)], dim=1)


def _uint32(x):
    x = x.view(torch.uint8).to(torch.int32)
    return (x[:, 0] | x[:, 1] << 8 | x[:, 2] << 16 | x[:, 3] << 24).unsqueeze(1)


def _scales_and_mins(scales):
    n = scales.shape[0]
    d, m, high = torch.split(scales.view(torch.uint8).reshape(n, 3, 4), 1, dim=1)
    scale = torch.cat([d & 0x3F, (high & 0x0F) | ((d >> 2) & 0x30)], dim=-1)
    minimum = torch.cat([m & 0x3F, (high >> 4) | ((m >> 2) & 0x30)], dim=-1)
    return scale.reshape(n, 8), minimum.reshape(n, 8)


def _bf16(blocks, *_args, dtype=None):
    return (blocks.view(torch.int16).to(torch.int32) << 16).view(torch.float32).to(dtype)


def _q8_0(blocks, *_args, dtype=None):
    d, values = _split(blocks, 2)
    return d.view(torch.float16).to(dtype) * values.view(torch.int8)


def _q6_k(blocks, *_args, dtype=None):
    n = blocks.shape[0]
    low, high, scales, d = _split(blocks, QK_K // 2, QK_K // 4, QK_K // 16)
    scales = scales.view(torch.int8).to(dtype)
    d = d.view(torch.float16).to(dtype)
    d = (d * scales).reshape(n, QK_K // 16, 1)
    low = low.reshape(n, -1, 1, 64) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape(1, 1, 2, 1)
    low = (low & 0x0F).reshape(n, -1, 32)
    high = high.reshape(n, -1, 1, 32) >> torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape(1, 1, 4, 1)
    high = (high & 0x03).reshape(n, -1, 32)
    q = (low | (high << 4)).to(torch.int8) - 32
    return (d * q.reshape(n, QK_K // 16, -1)).reshape(n, QK_K)


def _q5_k(blocks, *_args, dtype=None):
    n = blocks.shape[0]
    d, dmin, scales, high, low = _split(blocks, 2, 2, K_SCALE_SIZE, QK_K // 8)
    d = d.view(torch.float16).to(dtype)
    dmin = dmin.view(torch.float16).to(dtype)
    scale, minimum = _scales_and_mins(scales)
    d = (d * scale).reshape(n, -1, 1)
    dm = (dmin * minimum).reshape(n, -1, 1)
    low = low.reshape(n, -1, 1, 32) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape(1, 1, 2, 1)
    high = high.reshape(n, -1, 1, 32) >> torch.arange(8, device=d.device, dtype=torch.uint8).reshape(1, 1, 8, 1)
    q = (low & 0x0F).reshape(n, -1, 32) | ((high & 1).reshape(n, -1, 32) << 4)
    return (d * q - dm).reshape(n, QK_K)


def _q4_k(blocks, *_args, dtype=None):
    n = blocks.shape[0]
    d, dmin, scales, values = _split(blocks, 2, 2, K_SCALE_SIZE)
    d = d.view(torch.float16).to(dtype)
    dmin = dmin.view(torch.float16).to(dtype)
    scale, minimum = _scales_and_mins(scales)
    d = (d * scale).reshape(n, -1, 1)
    dm = (dmin * minimum).reshape(n, -1, 1)
    values = values.reshape(n, -1, 1, 32) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape(1, 1, 2, 1)
    values = (values & 0x0F).reshape(n, -1, 32)
    return (d * values - dm).reshape(n, QK_K)


def _q3_k(blocks, *_args, dtype=None):
    n = blocks.shape[0]
    mask, values, scales, d = _split(blocks, QK_K // 8, QK_K // 4, 12)
    d = d.view(torch.float16).to(dtype)
    low_scales, high_scales = scales[:, :8], scales[:, 8:]
    low_scales = low_scales.reshape(n, 1, 8) >> torch.tensor([0, 4], device=d.device, dtype=torch.uint8).reshape(1, 2, 1)
    high_scales = high_scales.reshape(n, 1, 4) >> torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape(1, 4, 1)
    scales = ((low_scales.reshape(n, 16) & 0x0F) | ((high_scales.reshape(n, 16) & 3) << 4)).to(torch.int8) - 32
    d = (d * scales).reshape(n, 16, 1)
    low = values.reshape(n, -1, 1, 32) >> torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape(1, 1, 4, 1)
    high = mask.reshape(n, -1, 1, 32) >> torch.arange(8, device=d.device, dtype=torch.uint8).reshape(1, 1, 8, 1)
    q = (low.reshape(n, 16, QK_K // 16) & 3).to(torch.int8) - (((high.reshape(n, 16, QK_K // 16) & 1) ^ 1) << 2)
    return (d * q).reshape(n, QK_K)


def _q2_k(blocks, *_args, dtype=None):
    n = blocks.shape[0]
    scales, values, d, dmin = _split(blocks, QK_K // 16, QK_K // 4, 2)
    d = d.view(torch.float16).to(dtype)
    dmin = dmin.view(torch.float16).to(dtype)
    dl = (d * (scales & 0xF)).reshape(n, QK_K // 16, 1)
    ml = (dmin * (scales >> 4)).reshape(n, QK_K // 16, 1)
    shift = torch.tensor([0, 2, 4, 6], device=d.device, dtype=torch.uint8).reshape(1, 1, 4, 1)
    values = (values.reshape(n, -1, 1, 32) >> shift) & 3
    return (dl * values.reshape(n, QK_K // 16, 16) - ml).reshape(n, -1)


DEQUANTIZERS = {
    gguf.GGMLQuantizationType.BF16: _bf16,
    gguf.GGMLQuantizationType.Q8_0: _q8_0,
    gguf.GGMLQuantizationType.Q6_K: _q6_k,
    gguf.GGMLQuantizationType.Q5_K: _q5_k,
    gguf.GGMLQuantizationType.Q4_K: _q4_k,
    gguf.GGMLQuantizationType.Q3_K: _q3_k,
    gguf.GGMLQuantizationType.Q2_K: _q2_k,
}


def dequantize(data: torch.Tensor, qtype, shape, *, device, dtype) -> torch.Tensor:
    data = data.to(device, non_blocking=True)
    if qtype == gguf.GGMLQuantizationType.F32:
        return data.view(torch.float32).reshape(shape).to(dtype)
    if qtype == gguf.GGMLQuantizationType.F16:
        return data.view(torch.float16).reshape(shape).to(dtype)
    if qtype not in DEQUANTIZERS:
        array = gguf.quants.dequantize(data.cpu().numpy(), qtype)
        return torch.from_numpy(array).reshape(shape).to(device=device, dtype=dtype)
    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    rows = data.reshape(-1, data.shape[-1]).view(torch.uint8)
    blocks = rows.reshape(rows.numel() // type_size, type_size)
    return DEQUANTIZERS[qtype](blocks, block_size, type_size, dtype=dtype).reshape(shape)

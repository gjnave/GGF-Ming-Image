from __future__ import annotations

from dataclasses import dataclass
import gc

import torch
from torch import nn
from torch.nn import functional as F
from tokenizers import Tokenizer

from .gguf_loader import GGUFState, tokenizer_json_bytes
from .quant_ops import QuantEmbedding, QuantExperts, QuantLinear, assign_gguf_weights


IMAGE_PATCH_TOKEN = 157157
PAD_TOKEN = 156892
IMAGE_BLOCK = "<image><imagePatch></image>"
PROMPT_TEMPLATE = (
    "<role>SYSTEM</role>你是一个友好的AI助手。\n\n"
    "detailed thinking off<|role_end|><role>HUMAN</role>{}"
    "<|role_end|><role>ASSISTANT</role>" + IMAGE_BLOCK
)


@dataclass
class BailingConfig:
    vocab_size: int = 157184
    hidden_size: int = 2048
    intermediate_size: int = 5120
    moe_intermediate_size: int = 512
    num_hidden_layers: int = 20
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    rope_dim: int = 64
    rope_theta: float = 600000.0
    rms_norm_eps: float = 1e-6
    num_experts: int = 256
    num_experts_per_tok: int = 8
    n_group: int = 8
    topk_group: int = 4
    routed_scaling_factor: float = 2.5


@dataclass
class ConnectorConfig:
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_hidden_layers: int = 28
    num_attention_heads: int = 12
    num_key_value_heads: int = 2
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(dim))

    def forward(self, x):
        normalized = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(x.dtype)


def _rope_matrix(position: torch.Tensor, dim: int, theta: float):
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=position.device, dtype=torch.float32) / dim))
    freqs = position.float().unsqueeze(-1) * inv
    cos = torch.cat((freqs, freqs), dim=-1).cos()
    sin = freqs.sin()
    return cos, sin, -sin


def _apply_rope(xq, xk, rope):
    cos, sin, neg_sin = rope
    while cos.ndim < xq.ndim:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
        neg_sin = neg_sin.unsqueeze(0)
    half = xq.shape[-1] // 2

    def rotate(x):
        original_dtype = x.dtype
        first, second = x[..., :half], x[..., half:]
        output = torch.cat((first * cos[..., :half] + second * neg_sin, first * sin + second * cos[..., half:]), dim=-1)
        return output.to(original_dtype)

    return rotate(xq), rotate(xk)


def _partial_rope(xq, xk, rope, rotary_dim: int):
    q_rot, q_pass = xq[..., :rotary_dim], xq[..., rotary_dim:]
    k_rot, k_pass = xk[..., :rotary_dim], xk[..., rotary_dim:]
    q_rot, k_rot = _apply_rope(q_rot, k_rot, rope)
    return torch.cat((q_rot, q_pass), -1), torch.cat((k_rot, k_pass), -1)


def _attention(q, k, v, mask=None):
    enable_gqa = q.shape[1] != k.shape[1]
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)
    return output.transpose(1, 2).reshape(output.shape[0], output.shape[2], -1)


class MLP(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.gate_proj = QuantLinear(hidden, intermediate, False)
        self.up_proj = QuantLinear(hidden, intermediate, False)
        self.down_proj = QuantLinear(intermediate, hidden, False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class BailingAttention(nn.Module):
    def __init__(self, config: BailingConfig):
        super().__init__()
        self.config = config
        out = (config.num_attention_heads + 2 * config.num_key_value_heads) * config.head_dim
        self.query_key_value = QuantLinear(config.hidden_size, out, False)
        self.q_norm = RMSNorm(config.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, config.rms_norm_eps)
        self.dense = QuantLinear(config.num_attention_heads * config.head_dim, config.hidden_size, False)

    def forward(self, x, mask, rope):
        batch, length, _ = x.shape
        qkv = self.query_key_value(x).view(batch, length, -1, self.config.head_dim).transpose(1, 2)
        q, k, v = qkv.split(
            (self.config.num_attention_heads, self.config.num_key_value_heads, self.config.num_key_value_heads),
            dim=1,
        )
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = _partial_rope(q, k, rope, self.config.rope_dim)
        return self.dense(_attention(q, k, v, mask))


class BailingGate(nn.Module):
    def __init__(self, config: BailingConfig):
        super().__init__()
        self.config = config
        self.proj = QuantLinear(config.hidden_size, config.num_experts, False)
        self.expert_bias = nn.Parameter(torch.empty(config.num_experts, dtype=torch.float32))

    def forward(self, x):
        scores = torch.sigmoid(self.proj(x.float()))
        routing = scores + self.expert_bias.to(scores.device)
        grouped = routing.view(routing.shape[0], self.config.n_group, -1)
        groups = torch.topk(grouped.topk(2, dim=-1).values.sum(-1), self.config.topk_group, dim=-1, sorted=False).indices
        mask = torch.zeros(routing.shape[0], self.config.n_group, dtype=torch.bool, device=x.device).scatter_(1, groups, True)
        indices = torch.topk(
            grouped.masked_fill(~mask.unsqueeze(-1), float("-inf")).view(routing.shape[0], -1),
            self.config.num_experts_per_tok,
            dim=-1,
            sorted=False,
        ).indices
        weights = torch.gather(scores, 1, indices)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * self.config.routed_scaling_factor
        return indices, weights


class BailingExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = QuantExperts()
        self.down_proj = QuantExperts()

    def forward(self, x, indices, weights):
        tokens, top_k = indices.shape
        order = torch.argsort(indices.reshape(-1))
        counts = torch.bincount(indices.reshape(-1), minlength=256).tolist()
        sorted_x = x[order // top_k]
        sorted_weights = weights.reshape(-1)[order].unsqueeze(1)
        sorted_out = torch.empty_like(sorted_x)
        with self.gate_up_proj.materialized(x) as gate_up, self.down_proj.materialized(x) as down:
            start = 0
            for expert, count in enumerate(counts):
                if count == 0:
                    continue
                current = sorted_x[start : start + count]
                fused = F.linear(current, gate_up[expert])
                gate, up = fused.chunk(2, dim=-1)
                activated = F.silu(gate) * up
                sorted_out[start : start + count] = F.linear(activated, down[expert]) * sorted_weights[start : start + count]
                start += count
        output = torch.empty_like(sorted_out)
        output[order] = sorted_out
        return output.view(tokens, top_k, -1).sum(1)


class BailingSparseMoE(nn.Module):
    def __init__(self, config: BailingConfig):
        super().__init__()
        self.gate = BailingGate(config)
        self.image_gate = BailingGate(config)
        self.experts = BailingExperts()
        self.shared_experts = MLP(config.hidden_size, config.moe_intermediate_size)

    def forward(self, x, image_mask):
        flat = x.reshape(-1, x.shape[-1])
        text_idx, text_weight = self.gate(flat)
        image_idx, image_weight = self.image_gate(flat)
        selector = image_mask.reshape(-1, 1)
        output = self.experts(
            flat,
            torch.where(selector, image_idx, text_idx),
            torch.where(selector, image_weight, text_weight),
        )
        return output.view_as(x) + self.shared_experts(x)


class BailingLayer(nn.Module):
    def __init__(self, config: BailingConfig, index: int):
        super().__init__()
        self.attention = BailingAttention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = MLP(config.hidden_size, config.intermediate_size) if index == 0 else BailingSparseMoE(config)

    def forward(self, x, mask, rope, image_mask):
        x = x + self.attention(self.input_layernorm(x), mask, rope)
        normalized = self.post_attention_layernorm(x)
        return x + (self.mlp(normalized) if isinstance(self.mlp, MLP) else self.mlp(normalized, image_mask))


class BailingModel(nn.Module):
    def __init__(self, config: BailingConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = QuantEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(BailingLayer(config, index) for index in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def _positions(self, length, blocks, device):
        t = torch.arange(length, device=device, dtype=torch.float32)
        for start, height, width in blocks:
            t[start + height * width :] -= height * width - 1
        h, w = t.clone(), t.clone()
        shift = 0
        for start, height, width in blocks:
            end = start + height * width
            t[start:end] = start - shift
            h[start:end] = start - shift + (torch.arange(height, device=device) - (height - 1) // 2).repeat_interleave(width)
            w[start:end] = start - shift + (torch.arange(width, device=device) - (width - 1) // 2).repeat(height)
            shift += height * width - 1
        return t, h, w

    def forward(self, embeddings, attention_mask, blocks):
        length = embeddings.shape[1]
        t, h, w = self._positions(length, blocks, embeddings.device)
        inv = 1.0 / (self.config.rope_theta ** (torch.arange(0, self.config.rope_dim, 2, device=embeddings.device, dtype=torch.float32) / self.config.rope_dim))
        freqs = t[:, None] * inv
        freqs[:, 0:24:2] = h[:, None] * inv[0:24:2]
        freqs[:, 1:24:2] = w[:, None] * inv[1:24:2]
        rope = (torch.cat((freqs, freqs), -1).cos(), freqs.sin(), -freqs.sin())
        negative = torch.finfo(embeddings.dtype).min / 4
        mask = torch.full((length, length), negative, dtype=embeddings.dtype, device=embeddings.device).triu_(1)
        mask = mask[None, None] + (attention_mask == 0).to(embeddings.dtype)[:, None, None, :] * negative
        image_mask = torch.zeros(embeddings.shape[:2], dtype=torch.bool, device=embeddings.device)
        for start, height, width in blocks:
            image_mask[:, start : start + height * width] = True
        captured = []
        x = embeddings
        for index, layer in enumerate(self.layers):
            if index in (5, 12):
                captured.append(x)
            x = layer(x, mask, rope, image_mask)
        x = self.norm(x)
        captured.append(x)
        return x, captured


class ConnectorAttention(nn.Module):
    def __init__(self, config: ConnectorConfig):
        super().__init__()
        inner = config.num_attention_heads * config.head_dim
        kv = config.num_key_value_heads * config.head_dim
        self.config = config
        self.q_proj = QuantLinear(config.hidden_size, inner, True)
        self.k_proj = QuantLinear(config.hidden_size, kv, True)
        self.v_proj = QuantLinear(config.hidden_size, kv, True)
        self.o_proj = QuantLinear(inner, config.hidden_size, False)

    def forward(self, x, rope):
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.config.num_attention_heads, self.config.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.config.num_key_value_heads, self.config.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.config.num_key_value_heads, self.config.head_dim).transpose(1, 2)
        q, k = _apply_rope(q, k, rope)
        return self.o_proj(_attention(q, k, v))


class ConnectorLayer(nn.Module):
    def __init__(self, config: ConnectorConfig):
        super().__init__()
        self.self_attn = ConnectorAttention(config)
        self.mlp = MLP(config.hidden_size, config.intermediate_size)
        self.input_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x, rope):
        x = x + self.self_attn(self.input_layernorm(x), rope)
        return x + self.mlp(self.post_attention_layernorm(x))


class Connector(nn.Module):
    def __init__(self, config: ConnectorConfig):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList(ConnectorLayer(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)

    def forward(self, x):
        positions = torch.arange(x.shape[1], device=x.device)
        rope = _rope_matrix(positions, self.config.head_dim, self.config.rope_theta)
        for layer in self.layers:
            x = layer(x, rope)
        return self.norm(x)


class LingMiniEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.thinker = BailingModel(BailingConfig())
        self.connector = Connector(ConnectorConfig())
        self.query_tokens = nn.Parameter(torch.empty(256, 2048))
        self.proj_in = QuantLinear(2048, 1536, True)
        self.proj_out = QuantLinear(1536, 2560, True)
        self.proj_directvlm = nn.Sequential(RMSNorm(6144, 1e-5), QuantLinear(6144, 3840, True))
        self.tokenizer: Tokenizer | None = None

    @classmethod
    def from_gguf(cls, state: GGUFState):
        model = cls()
        tokenizer_weight = state.tensors.get("tokenizer_json")
        if tokenizer_weight is None:
            raise RuntimeError("Ling Mini GGUF does not contain tokenizer_json")
        model.tokenizer = Tokenizer.from_str(tokenizer_json_bytes(tokenizer_weight).decode("utf-8"))
        loaded, _ignored = assign_gguf_weights(
            model,
            state.tensors,
            ignored_prefixes=("vision.", "linear_proj.", "thinker.lm_head.", "tokenizer_json"),
        )
        required = [
            "thinker.embed_tokens.weight",
            "query_tokens",
            "proj_in.weight",
            "proj_out.weight",
            "proj_directvlm.1.weight",
        ]
        absent = [name for name in required if name not in loaded]
        if absent:
            raise RuntimeError(f"Ling Mini GGUF is missing required tensors: {absent}")
        return model

    @torch.inference_mode()
    def encode(self, prompt: str, device: torch.device):
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty")
        text = PROMPT_TEMPLATE.format(prompt.strip())
        token_ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        try:
            query_index = token_ids.index(IMAGE_PATCH_TOKEN)
        except ValueError as exc:
            raise RuntimeError("Tokenizer did not produce the Ming query token") from exc

        before = torch.tensor([token_ids[:query_index]], device=device, dtype=torch.long)
        after = torch.tensor([token_ids[query_index + 1 :]], device=device, dtype=torch.long)
        pieces = []
        if before.numel():
            pieces.append(self.thinker.embed_tokens(before))
        start = sum(piece.shape[1] for piece in pieces)
        pieces.append(self.query_tokens.to(device=device, dtype=torch.bfloat16).unsqueeze(0))
        if after.numel():
            pieces.append(self.thinker.embed_tokens(after))
        embeddings = torch.cat(pieces, dim=1).to(torch.bfloat16)
        attention = torch.ones(embeddings.shape[:2], device=device, dtype=torch.long)
        hidden, captured = self.thinker(embeddings, attention, [(start, 1, 256)])
        cap_feats = self.proj_out(self.connector(self.proj_in(hidden[:, start : start + 256])))
        direct = torch.cat([value[:, : max(start - 1, 1)] for value in captured], dim=-1)
        direct = self.proj_directvlm(direct)
        return cap_feats.float().cpu(), direct.float().cpu()


def release_model(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

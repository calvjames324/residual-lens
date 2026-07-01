from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.core.config import Config
from src.hooks import HookPoint


class Rope(nn.Module):
    def __init__(self, head_dim: int, theta: float):
        super().__init__()
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def get_cos_sin(
        self, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq.to(position_ids.device)
        freqs = torch.einsum("bt,d->btd", position_ids.float(), inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().unsqueeze(2)
        sin = emb.sin().unsqueeze(2)
        return cos.transpose(1, 2), sin.transpose(1, 2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x_first, x_second = x.chunk(2, dim=-1)
    rotated = torch.cat([-x_second, x_first], dim=-1)
    return x * cos + rotated * sin


class RmsNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (norm * self.weight).to(dtype)


class Attention(nn.Module):
    def __init__(self, config: Config, layer_index: int):
        super().__init__()
        self.config = config
        self.layer_index = layer_index
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_groups = self.num_heads // self.num_key_value_heads

        hidden_size = config.hidden_size
        self.q_proj = nn.Linear(
            hidden_size,
            self.num_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hidden_size, bias=False)
        self.q_norm = RmsNorm(self.head_dim, config.rms_norm_eps) if config.use_qk_norm else None
        self.k_norm = RmsNorm(self.head_dim, config.rms_norm_eps) if config.use_qk_norm else None
        self.rope = Rope(self.head_dim, config.rope_theta)

        prefix = f"layers.{layer_index}.attention"
        self.input_hook = HookPoint(f"{prefix}.input")
        self.query_hook = HookPoint(f"{prefix}.query")
        self.key_hook = HookPoint(f"{prefix}.key")
        self.value_hook = HookPoint(f"{prefix}.value")
        self.scores_hook = HookPoint(f"{prefix}.scores")
        self.probabilities_hook = HookPoint(f"{prefix}.probabilities")
        self.output_hook = HookPoint(f"{prefix}.output")

    def build_causal_mask(
        self,
        query_length: int,
        key_length: int,
        device: torch.device,
    ) -> torch.Tensor:
        past_length = key_length - query_length
        query_positions = torch.arange(
            past_length,
            past_length + query_length,
            device=device,
        ).unsqueeze(-1)
        key_positions = torch.arange(key_length, device=device).unsqueeze(0)
        return key_positions <= query_positions

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        use_manual_attention: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        batch_size, sequence_length, _ = x.shape
        x = self.input_hook(x)

        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(
            batch_size, sequence_length, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = k.view(
            batch_size, sequence_length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)
        v = v.view(
            batch_size, sequence_length, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        cos, sin = self.rope.get_cos_sin(position_ids)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        q = self.query_hook(q)
        k = self.key_hook(k)
        v = self.value_hook(v)

        if past_key_value is not None:
            k = torch.cat([past_key_value[0], k], dim=2)
            v = torch.cat([past_key_value[1], v], dim=2)

        present_key_value = (k, v) if use_cache else None

        if self.num_groups > 1:
            k = k.repeat_interleave(self.num_groups, dim=1)
            v = v.repeat_interleave(self.num_groups, dim=1)

        if use_manual_attention:
            scale = self.head_dim ** -0.5
            scores = torch.matmul(q, k.transpose(-1, -2)) * scale

            if attention_mask is not None:
                scores = scores + attention_mask
            elif sequence_length > 1:
                causal_mask = self.build_causal_mask(
                    query_length=q.shape[2],
                    key_length=k.shape[2],
                    device=q.device,
                )
                min_value = torch.finfo(scores.dtype).min
                scores = scores.masked_fill(~causal_mask.view(1, 1, q.shape[2], k.shape[2]), min_value)

            scores = self.scores_hook(scores)
            probabilities = torch.softmax(scores, dim=-1)
            probabilities = self.probabilities_hook(probabilities)
            output = torch.matmul(probabilities, v)
        else:
            is_causal = attention_mask is None and sequence_length > 1
            output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attention_mask,
                is_causal=is_causal,
                scale=self.head_dim**-0.5,
            )

        output = (
            output.transpose(1, 2)
            .contiguous()
            .view(batch_size, sequence_length, self.num_heads * self.head_dim)
        )
        output = self.o_proj(output)
        output = self.output_hook(output)
        return output, present_key_value


class Mlp(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        hidden_size = config.hidden_size
        intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    def __init__(self, config: Config, layer_index: int):
        super().__init__()
        self.input_layer_norm = RmsNorm(config.hidden_size, config.rms_norm_eps)
        self.attention = Attention(config, layer_index)
        self.post_attention_layer_norm = RmsNorm(
            config.hidden_size, config.rms_norm_eps
        )
        self.mlp = Mlp(config)

        prefix = f"layers.{layer_index}"
        self.residual_pre_hook = HookPoint(f"{prefix}.residual_pre")
        self.attention_input_hook = HookPoint(f"{prefix}.attention_input")
        self.attention_output_hook = HookPoint(f"{prefix}.attention_output")
        self.residual_mid_hook = HookPoint(f"{prefix}.residual_mid")
        self.mlp_input_hook = HookPoint(f"{prefix}.mlp_input")
        self.mlp_output_hook = HookPoint(f"{prefix}.mlp_output")
        self.residual_post_hook = HookPoint(f"{prefix}.residual_post")

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        use_manual_attention: bool = False,
    ) -> tuple[torch.Tensor, Optional[tuple[torch.Tensor, torch.Tensor]]]:
        residual = self.residual_pre_hook(x)
        attention_input = self.input_layer_norm(residual)
        attention_input = self.attention_input_hook(attention_input)
        attention_output, present_key_value = self.attention(
            attention_input,
            position_ids,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
            use_manual_attention=use_manual_attention,
        )
        attention_output = self.attention_output_hook(attention_output)
        x = self.residual_mid_hook(residual + attention_output)

        residual = x
        mlp_input = self.post_attention_layer_norm(x)
        mlp_input = self.mlp_input_hook(mlp_input)
        mlp_output = self.mlp(mlp_input)
        mlp_output = self.mlp_output_hook(mlp_output)
        x = self.residual_post_hook(residual + mlp_output)
        return x, present_key_value

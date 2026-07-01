from typing import Optional

import torch
import torch.nn as nn

from src.core.config import Config
from src.core.generation import generate
from src.core.layers import DecoderLayer, RmsNorm
from src.hooks import HookPoint


class Model(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [DecoderLayer(config, layer_index) for layer_index in range(config.num_hidden_layers)]
        )
        self.norm = RmsNorm(config.hidden_size, config.rms_norm_eps)

        self.embedding_hook = HookPoint("embedding")
        self.final_norm_hook = HookPoint("final_norm")
        self.interventions = nn.ModuleDict()

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[list] = None,
        use_cache: bool = False,
        use_manual_attention: bool = False,
    ) -> tuple[torch.Tensor, Optional[list]]:
        batch_size, sequence_length = input_ids.shape

        if position_ids is None:
            past_length = past_key_values[0][0].shape[2] if past_key_values else 0
            position_ids = torch.arange(
                past_length,
                past_length + sequence_length,
                device=input_ids.device,
            ).unsqueeze(0).expand(batch_size, -1)

        x = self.embed_tokens(input_ids)
        x = self.embedding_hook(x)

        new_cache = [] if use_cache else None
        past_key_values = past_key_values or [None] * len(self.layers)

        for layer_index, layer in enumerate(self.layers):
            x, present_key_value = layer(
                x,
                position_ids,
                attention_mask,
                past_key_values[layer_index],
                use_cache,
                use_manual_attention,
            )
            if use_cache:
                new_cache.append(present_key_value)

        x = self.norm(x)
        x = self.final_norm_hook(x)
        return x, new_cache

    def get_hook_points(self) -> dict[str, HookPoint]:
        return {
            module.name: module
            for module in self.modules()
            if isinstance(module, HookPoint)
        }

    def add_hook(self, name: str, handler):
        self.get_hook_points()[name].add_handler(handler)

    def clear_hooks(self):
        for hook_point in self.get_hook_points().values():
            hook_point.clear_handlers()

    def set_intervention(self, name: str, intervention: nn.Module):
        hook_point = self.get_hook_points()[name]
        safe_name = name.replace(".", "__")
        self.interventions[safe_name] = intervention
        hook_point.set_intervention(self.interventions[safe_name])

    def clear_intervention(self, name: str):
        hook_point = self.get_hook_points()[name]
        hook_point.clear_intervention()
        safe_name = name.replace(".", "__")
        if safe_name in self.interventions:
            del self.interventions[safe_name]

    def clear_interventions(self):
        for hook_point in self.get_hook_points().values():
            hook_point.clear_intervention()
        self.interventions = nn.ModuleDict()


class CausalLm(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.model = Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[list] = None,
        use_cache: bool = False,
        use_manual_attention: bool = False,
    ) -> tuple[torch.Tensor, Optional[list]]:
        hidden_states, cache = self.model(
            input_ids,
            position_ids,
            attention_mask,
            past_key_values,
            use_cache,
            use_manual_attention,
        )
        logits = self.lm_head(hidden_states)
        return logits, cache

    def get_hook_points(self) -> dict[str, HookPoint]:
        return self.model.get_hook_points()

    def add_hook(self, name: str, handler):
        self.model.add_hook(name, handler)

    def clear_hooks(self):
        self.model.clear_hooks()

    def set_intervention(self, name: str, intervention: nn.Module):
        self.model.set_intervention(name, intervention)

    def clear_intervention(self, name: str):
        self.model.clear_intervention(name)

    def clear_interventions(self):
        self.model.clear_interventions()

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str,
        dtype: torch.dtype = torch.float32,
        device: str = "cpu",
    ) -> "CausalLm":
        from src.core.checkpoint import load_pretrained_model

        return load_pretrained_model(cls, model_dir=model_dir, dtype=dtype, device=device)

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: int = 151_645,
        use_cache: bool = True,
        compile_model: bool = False,
    ) -> torch.Tensor:
        return generate(
            self,
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=eos_token_id,
            use_cache=use_cache,
            compile_model=compile_model,
        )

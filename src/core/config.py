from dataclasses import dataclass


@dataclass
class Config:
    vocab_size: int = 151_936
    hidden_size: int = 896
    intermediate_size: int = 4_864
    num_hidden_layers: int = 24
    num_attention_heads: int = 14
    num_key_value_heads: int = 2
    head_dim: int = 64
    attention_bias: bool = True
    model_type: str = "qwen2"
    use_qk_norm: bool = False
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 131_072
    tie_word_embeddings: bool = True
    use_sliding_window: bool = False
    sliding_window: int = 4_096

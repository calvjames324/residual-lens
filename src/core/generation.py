import torch


def sample(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits / temperature

    if top_k > 0:
        top_k = min(top_k, logits.size(-1))
        top_values, _ = torch.topk(logits, top_k)
        threshold = top_values[:, -1].unsqueeze(-1)
        logits = logits.masked_fill(logits < threshold, float("-inf"))

    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, dim=-1, descending=True)
        sorted_probs = sorted_logits.softmax(dim=-1)
        cumulative_probs = sorted_probs.cumsum(dim=-1)
        remove_mask = (cumulative_probs - sorted_probs) > top_p
        sorted_logits[remove_mask] = float("-inf")
        logits = sorted_logits.scatter(1, sorted_indices, sorted_logits)

    probs = logits.softmax(dim=-1)
    return torch.multinomial(probs, num_samples=1)


@torch.inference_mode()
def generate(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int = 128,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    eos_token_id: int = 151_645,
    use_cache: bool = True,
    compile_model: bool = False,
) -> torch.Tensor:
    device = input_ids.device
    batch_size = input_ids.shape[0]

    forward_model = (
        torch.compile(model, fullgraph=False, mode="reduce-overhead")
        if compile_model
        else model
    )

    generated = input_ids.clone()
    past_key_values = None

    logits, past_key_values = forward_model(generated, use_cache=use_cache)
    next_token = sample(logits[:, -1, :], temperature, top_k, top_p)
    generated = torch.cat([generated, next_token], dim=1)

    for _ in range(max_new_tokens - 1):
        if (next_token == eos_token_id).all():
            break

        past_length = (
            past_key_values[0][0].shape[2]
            if past_key_values
            else generated.shape[1] - 1
        )
        position_ids = torch.tensor([[past_length]], device=device).expand(
            batch_size, -1
        )

        logits, past_key_values = forward_model(
            next_token,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        next_token = sample(logits[:, -1, :], temperature, top_k, top_p)
        generated = torch.cat([generated, next_token], dim=1)

    return generated

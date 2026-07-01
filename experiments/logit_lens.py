import json
import logging
import sys
from pathlib import Path

import torch

root_dir = Path(__file__).resolve().parents[1]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

from src.model import CausalLm
from src.text import clean_generated_text
from src.tokenizer import Tokenizer


results_dir = Path("results") / "logit_lens"
results_dir.mkdir(parents=True, exist_ok=True)
log_path = results_dir / "logit_lens.log"
json_path = results_dir / "logit_lens.json"

logging.basicConfig(
    filename=log_path,
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)


def get_default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def collect_top_logits(tokenizer: Tokenizer, logits: torch.Tensor, count: int) -> list[dict]:
    top_items = []
    sorted_ids = torch.argsort(logits, descending=True)

    for token_id_tensor in sorted_ids:
        token_id = int(token_id_tensor.item())
        if tokenizer.is_special(token_id):
            continue
        top_items.append(
            {
                "token_id": token_id,
                "piece": tokenizer.token_piece(token_id),
                "logit": float(logits[token_id].item()),
            }
        )
        if len(top_items) == count:
            break

    return top_items


@torch.inference_mode()
def generate_with_logging(
    model: CausalLm,
    tokenizer: Tokenizer,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    top_logits_count: int,
) -> dict:
    generated = input_ids.clone()
    answer_token_ids: list[int] = []
    token_logs: list[dict] = []
    past_key_values = None
    next_input_ids = generated
    position_ids = None

    for _ in range(max_new_tokens):
        logits, past_key_values = model(
            next_input_ids,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=True,
        )
        next_token_logits = logits[0, -1, :].detach().float().cpu()
        next_token_id = int(torch.argmax(next_token_logits).item())

        if tokenizer.is_special(next_token_id):
            break

        answer_token_ids.append(next_token_id)
        token_logs.append(
            {
                "token_id": next_token_id,
                "piece": tokenizer.token_piece(next_token_id),
                "top_logits": collect_top_logits(tokenizer, next_token_logits, top_logits_count),
            }
        )

        next_input_ids = torch.tensor([[next_token_id]], device=input_ids.device)
        generated = torch.cat([generated, next_input_ids], dim=1)
        past_length = past_key_values[0][0].shape[2]
        position_ids = torch.tensor([[past_length]], device=input_ids.device)

    answer_text = clean_generated_text(tokenizer.decode_answer(answer_token_ids))
    return {
        "answer_token_ids": answer_token_ids,
        "answer_text": answer_text,
        "token_logs": token_logs,
    }


def attach_intermediate_decoder(model: CausalLm, layer_index: int):
    target_name = f"layers.{layer_index}.residual_post"
    saved = {}

    def capture_intermediate(tensor, hook_point):
        saved[hook_point.name] = tensor
        return tensor

    def route_to_unembedding(tensor, hook_point):
        intermediate = saved[target_name]
        return model.model.norm(intermediate)

    model.add_hook(target_name, capture_intermediate)
    model.add_hook("final_norm", route_to_unembedding)


def run_layer(
    model: CausalLm,
    tokenizer: Tokenizer,
    input_ids: torch.Tensor,
    layer_index: int | None,
    max_new_tokens: int,
    top_logits_count: int,
) -> dict:
    model.clear_hooks()

    if layer_index is not None:
        attach_intermediate_decoder(model, layer_index)
        layer_name = str(layer_index)
    else:
        layer_name = "28"

    result = generate_with_logging(
        model=model,
        tokenizer=tokenizer,
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        top_logits_count=top_logits_count,
    )
    model.clear_hooks()

    return {
        "layer": layer_name,
        "mode": "intermediate" if layer_index is not None else "final",
        **result,
    }


def main():
    model_dir = "./models/qwen2_5_1_5b_instruct"
    prompt = "What is 12x13?"
    max_new_tokens = 32
    top_logits_count = 20
    dtype = torch.float32
    device = get_default_device()

    logging.info("loading model from %s", model_dir)
    model = CausalLm.from_pretrained(model_dir, dtype=dtype, device=device)
    tokenizer = Tokenizer(model_dir)
    input_ids = torch.tensor([tokenizer.encode_chat(prompt)], dtype=torch.long, device=device)

    layer_indices = list(range(20, model.config.num_hidden_layers))
    results = []

    for layer_index in layer_indices:
        logging.info("running layer %s", layer_index)
        results.append(
            run_layer(
                model=model,
                tokenizer=tokenizer,
                input_ids=input_ids,
                layer_index=layer_index,
                max_new_tokens=max_new_tokens,
                top_logits_count=top_logits_count,
            )
        )

    logging.info("running final output")
    results.append(
        run_layer(
            model=model,
            tokenizer=tokenizer,
            input_ids=input_ids,
            layer_index=None,
            max_new_tokens=max_new_tokens,
            top_logits_count=top_logits_count,
        )
    )

    payload = {
        "model_dir": model_dir,
        "prompt": prompt,
        "layers": results,
    }

    with open(json_path, "w") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)

    logging.info("wrote results to %s", json_path)


if __name__ == "__main__":
    main()

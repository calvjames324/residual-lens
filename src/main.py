import sys
from pathlib import Path

import torch

root_dir = Path(__file__).resolve().parents[1]
if str(root_dir) not in sys.path:
    sys.path.append(str(root_dir))

from src.core.checkpoint import inspect_checkpoint
from src.model import CausalLm
from src.text import clean_generated_text
from src.tokenizer import Tokenizer


def get_default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Qwen from-scratch PyTorch runner")
    parser.add_argument("--model_dir", default="./models/qwen2_5_1_5b_instruct", help="Path to downloaded checkpoint directory")
    parser.add_argument("--prompt", default="The capital of France is", help="Text prompt")
    parser.add_argument("--max_tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--device", default=get_default_device())
    parser.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--compile", action="store_true", help="torch.compile the model")
    parser.add_argument("--inspect", action="store_true", help="Only inspect checkpoint weight shapes and exit")
    args = parser.parse_args()

    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map[args.dtype]

    if args.inspect:
        inspect_checkpoint(args.model_dir)
        return

    print(f"Loading model from {args.model_dir} ...")
    model = CausalLm.from_pretrained(args.model_dir, dtype=dtype, device=args.device)

    tokenizer = None
    try:
        tokenizer = Tokenizer(args.model_dir)
        input_ids = torch.tensor([
            tokenizer.encode_chat(args.prompt)
        ], dtype=torch.long, device=args.device)
    except FileNotFoundError:
        print("tokenizer.json not found, using random token ids for demo.")
        input_ids = torch.randint(0, 1000, (1, 10), device=args.device)

    print(f"\nPrompt: {args.prompt!r}")
    print("Generating...\n")

    output = model.generate(
        input_ids,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        compile_model=args.compile,
    )

    if tokenizer is not None:
        try:
            print("Output:", clean_generated_text(tokenizer.decode(output[0].tolist())))
            return
        except Exception:
            pass

    print("Token ids:", output[0].tolist())


if __name__ == "__main__":
    main()

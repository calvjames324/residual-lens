from pathlib import Path

from tokenizers import Tokenizer as HfTokenizer


class Tokenizer:
    def __init__(self, model_dir: str):
        import json

        tokenizer_path = Path(model_dir) / "tokenizer.json"
        tokenizer_config_path = Path(model_dir) / "tokenizer_config.json"
        if not tokenizer_path.exists():
            raise FileNotFoundError(f"tokenizer.json not found in {model_dir}")

        self.tokenizer = HfTokenizer.from_file(str(tokenizer_path))
        self.eos_token_id = 151_645
        self.bos_token_id = 151_643
        self.special_token_ids: set[int] = set()

        if tokenizer_config_path.exists():
            with open(tokenizer_config_path) as file:
                tokenizer_config = json.load(file)

            eos_token = self.get_token_content(tokenizer_config.get("eos_token"))
            bos_token = self.get_token_content(tokenizer_config.get("bos_token"))
            if eos_token is not None:
                eos_token_id = self.tokenizer.token_to_id(eos_token)
                if eos_token_id is not None:
                    self.eos_token_id = eos_token_id
            if bos_token is not None:
                bos_token_id = self.tokenizer.token_to_id(bos_token)
                if bos_token_id is not None:
                    self.bos_token_id = bos_token_id

            added_tokens = tokenizer_config.get("added_tokens_decoder", {})
            for token_id, token_info in added_tokens.items():
                if token_info.get("special"):
                    self.special_token_ids.add(int(token_id))

        self.special_token_ids.add(self.eos_token_id)
        self.special_token_ids.add(self.bos_token_id)

    @staticmethod
    def get_token_content(token) -> str | None:
        if token is None:
            return None
        if isinstance(token, str):
            return token
        if isinstance(token, dict):
            return token.get("content")
        return None

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids

    def encode_chat(self, user_prompt: str) -> list[int]:
        text = (
            f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        return self.encode(text)

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=False)

    def decode_answer(self, token_ids: list[int]) -> str:
        answer_ids = [token_id for token_id in token_ids if token_id not in self.special_token_ids]
        return self.decode(answer_ids)

    def is_special(self, token_id: int) -> bool:
        return token_id in self.special_token_ids

    def token_piece(self, token_id: int) -> str:
        token = self.tokenizer.id_to_token(token_id)
        if token is None:
            return self.decode([token_id])
        return token

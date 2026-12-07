from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch
from tokenizers import Tokenizer

from core.model import PythonMindModel


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    backend: str
    checkpoint: str | None
    tokenizer: str | None
    description: str


MODEL_SPECS = {
    "core": ModelSpec(
        "core",
        "core",
        "checkpoints/pythonmind_core.pt",
        "tokenizer/pythonmind_bpe.json",
        "Baseline experimental model",
    ),
    "combined": ModelSpec(
        "combined",
        "core",
        "checkpoints/pythonmind_combined_core.pt",
        "tokenizer/pythonmind_combined_bpe.json",
        "Combined-corpus model",
    ),
    "config-c": ModelSpec(
        "config-c",
        "core",
        "checkpoints/pythonmind_config_c.pt",
        "tokenizer/pythonmind_combined_bpe.json",
        "Config C experiment model",
    ),
    "config-d": ModelSpec(
        "config-d",
        "core",
        "checkpoints/pythonmind_config_d.pt",
        "tokenizer/pythonmind_targeted_bpe.json",
        "Targeted Config D experiment model",
    ),
    "config-e": ModelSpec(
        "config-e",
        "core",
        "checkpoints/pythonmind_config_e_final.pt",
        "tokenizer/pythonmind_targeted_bpe.json",
        "Latest targeted Config E experiment model",
    ),
    "pro": ModelSpec(
        "pro",
        "transformers",
        "Qwen/Qwen2.5-Coder-0.5B-Instruct",
        None,
        "Compact pretrained 0.5B Python/code model (Apache 2.0)",
    ),
}


class PythonMindInference:
    def __init__(
        self,
        spec: ModelSpec,
        device: str | torch.device = "cpu",
    ) -> None:
        self.spec = spec
        self.device = torch.device(device)

        if spec.backend == "transformers":
            from core.pro_inference import TransformersCodeInference

            if spec.checkpoint is None:
                raise ValueError("Transformer model spec has no model ID")
            self.engine = TransformersCodeInference(
                spec.checkpoint,
                device=self.device,
            )
            self.checkpoint_metadata = {
                "model_id": spec.checkpoint,
                "license": "Apache 2.0",
                "parameters": "0.5B",
            }
            return

        checkpoint_path = PROJECT_ROOT / spec.checkpoint
        tokenizer_path = PROJECT_ROOT / spec.tokenizer

        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

        self.device = torch.device(device)
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True,
        )

        required = (
            "model_state_dict",
            "vocab_size",
            "embedding_dim",
            "num_heads",
            "num_layers",
            "max_seq_length",
        )
        missing = [key for key in required if key not in checkpoint]
        if missing:
            raise ValueError(
                f"Checkpoint is missing required keys: {', '.join(missing)}"
            )

        tokenizer_vocab = self.tokenizer.get_vocab_size()
        if checkpoint["vocab_size"] != tokenizer_vocab:
            raise ValueError(
                "Checkpoint and tokenizer vocabulary sizes differ "
                f"(checkpoint={checkpoint['vocab_size']}, "
                f"tokenizer={tokenizer_vocab})"
            )

        self.model = PythonMindModel(
            vocab_size=checkpoint["vocab_size"],
            embedding_dim=checkpoint["embedding_dim"],
            num_heads=checkpoint["num_heads"],
            num_layers=checkpoint["num_layers"],
            max_seq_length=checkpoint["max_seq_length"],
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        self.spec = spec
        self.checkpoint_metadata = {
            key: value
            for key, value in checkpoint.items()
            if key != "model_state_dict"
        }

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 40,
        temperature: float = 0.8,
        top_k: int | None = 50,
        top_p: float | None = 0.95,
        seed: int | None = None,
    ) -> str:
        if self.spec.backend == "transformers":
            return self.engine.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=seed,
            )

        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        if max_new_tokens < 1 or max_new_tokens > 512:
            raise ValueError("max_new_tokens must be between 1 and 512")
        if temperature < 0.05 or temperature > 2.0:
            raise ValueError("temperature must be between 0.05 and 2.0")
        if top_p is not None and not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be between 0 and 1")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be at least 1")

        if seed is not None:
            torch.manual_seed(seed)

        encoded = self.tokenizer.encode(prompt)
        if not encoded.ids:
            raise ValueError("prompt produced no tokens")

        input_ids = torch.tensor([encoded.ids], dtype=torch.long, device=self.device)
        eos_id = self.tokenizer.token_to_id("[EOS]")

        self.model.eval()
        with torch.no_grad():
            for _ in range(max_new_tokens):
                context = input_ids[:, -self.model.max_seq_length :]
                logits = self.model(context)[:, -1, :]

                if temperature > 0:
                    logits = logits / temperature

                if top_k is not None:
                    top_k = min(max(top_k, 1), logits.size(-1))
                    threshold = torch.topk(logits, top_k, dim=-1).values[:, -1:]
                    logits = logits.masked_fill(logits < threshold, float("-inf"))

                if top_p is not None:
                    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                    cumulative_probs = torch.cumsum(
                        torch.softmax(sorted_logits, dim=-1),
                        dim=-1,
                    )
                    remove = cumulative_probs > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    logits = torch.zeros_like(logits).scatter(
                        -1,
                        sorted_indices,
                        sorted_logits,
                    )

                probabilities = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
                input_ids = torch.cat((input_ids, next_token), dim=1)

                if eos_id is not None and next_token.item() == eos_id:
                    break

        return self.tokenizer.decode(
            input_ids[0].tolist(),
            skip_special_tokens=True,
        )


def get_model_spec(name: str) -> ModelSpec:
    try:
        return MODEL_SPECS[name]
    except KeyError as error:
        available = ", ".join(MODEL_SPECS)
        raise ValueError(f"Unknown model '{name}'. Available models: {available}") from error


def list_model_specs() -> Iterator[ModelSpec]:
    return iter(MODEL_SPECS.values())

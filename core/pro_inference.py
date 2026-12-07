from __future__ import annotations

from pathlib import Path

import torch


class TransformersCodeInference:
    def __init__(self, model_id: str, device: str | torch.device = "cpu") -> None:
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "The 'transformers' package is required for the pro model "
                "(install it with: pip install transformers)"
            ) from error

        self.model_id = model_id
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id,
            trust_remote_code=False,
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            trust_remote_code=False,
        )
        self.model.to(self.device)
        self.model.eval()

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_k: int | None = 50,
        top_p: float | None = 0.95,
        seed: int | None = None,
    ) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        if max_new_tokens < 1 or max_new_tokens > 1024:
            raise ValueError("max_new_tokens must be between 1 and 1024")
        if temperature < 0.05 or temperature > 2.0:
            raise ValueError("temperature must be between 0.05 and 2.0")

        if seed is not None:
            torch.manual_seed(seed)

        system_prompt = (
            "You are a Python programming assistant. "
            "Write correct, focused Python solutions. When generating a program, "
            "do not call input() or wait for keyboard input unless the user "
            "explicitly requests interactive input. Use clear default/example "
            "values and show a runnable example call when appropriate. Keep "
            "generated solutions concise. Use no prose unless the user asks "
            "for an explanation."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]

        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            text = f"{system_prompt}\n\nUser: {prompt}\n\nAssistant:"

        inputs = self.tokenizer(text, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )

        prompt_length = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0, prompt_length:]
        return self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True,
        ).strip()

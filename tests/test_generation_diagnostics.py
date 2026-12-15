from types import SimpleNamespace

import torch

from core.diagnose_generation import trace_generation
from core.audit_targeted_corpus import audit_corpora


class TinyTokenizer:
    def encode(self, text):
        return SimpleNamespace(ids=[1, 2])

    def decode(self, ids, skip_special_tokens=True):
        return "prompt" if ids == [1, 2] else "prompt"

    def id_to_token(self, token_id):
        return {0: "code", 1: "prompt", 2: "next", 3: "[EOS]"}.get(token_id)


class EosModel:
    max_seq_length = 8

    def eval(self):
        return self

    def __call__(self, input_ids):
        logits = torch.zeros((1, input_ids.shape[1], 4))
        logits[:, -1, 3] = 5
        return logits


def test_trace_generation_records_eos_probability_and_rank():
    result = trace_generation(
        EosModel(), TinyTokenizer(), "prompt", eos_id=3, max_new_tokens=4
    )
    assert result["stop_reason"] == "eos"
    assert result["generated_token_count"] == 1
    assert result["steps"][0]["eos_rank"] == 1
    assert result["steps"][0]["eos_probability"] > 0.9


def test_corpus_audit_reports_split_overlap_and_token_lengths(tmp_path):
    train = tmp_path / "train.py"
    validation = tmp_path / "validation.py"
    train.write_text("def alpha(x):\n    return x + 1\n", encoding="utf-8")
    validation.write_text("def beta(x):\n    return x + 1\n", encoding="utf-8")
    tokenizer = SimpleNamespace(encode=lambda code: SimpleNamespace(ids=[1, 2, 3]))
    report = audit_corpora(train, validation, tokenizer, max_seq_length=8)
    assert report["train"]["function_count"] == 1
    assert report["validation"]["function_count"] == 1
    assert report["cross_split_name_overlap"] == []
    assert report["cross_split_identical_ast_count"] == 0
    assert report["train"]["token_count"]["maximum"] == 3

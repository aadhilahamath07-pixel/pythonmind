"""Trace greedy decoding to identify premature EOS and prompt/tokenizer issues."""
import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from core.evaluate_benchmark import build_prompt, load_tasks
from core.model import PythonMindModel


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK = ROOT / "benchmarks" / "v1" / "tasks.json"
DEFAULT_TOKENIZER = ROOT / "tokenizer" / "pythonmind_targeted_bpe.json"


def trace_generation(model, tokenizer, prompt, eos_id, max_new_tokens=100, top_k=5):
    """Return decoded output plus per-step EOS probability/rank and top tokens."""
    encoded = tokenizer.encode(prompt)
    input_ids = torch.tensor([encoded.ids], dtype=torch.long)
    initial_length = input_ids.shape[1]
    prompt_round_trip = tokenizer.decode(encoded.ids, skip_special_tokens=False)
    steps = []
    stop_reason = "max_new_tokens"

    model.eval()
    with torch.no_grad():
        for step_index in range(max_new_tokens):
            context = input_ids[:, -model.max_seq_length:]
            logits = model(context)[0, -1, :]
            probabilities = torch.softmax(logits, dim=-1)
            eos_logit = logits[eos_id]
            eos_probability = probabilities[eos_id].item()
            eos_rank = int((logits > eos_logit).sum().item()) + 1

            count = min(top_k, logits.numel())
            top_values, top_ids = torch.topk(logits, count)
            top_tokens = []
            for token_id, token_logit in zip(top_ids.tolist(), top_values.tolist()):
                top_tokens.append({
                    "id": token_id,
                    "token": tokenizer.id_to_token(token_id),
                    "logit": float(token_logit),
                    "probability": probabilities[token_id].item(),
                })

            next_token = int(torch.argmax(logits).item())
            steps.append({
                "step": step_index + 1,
                "eos_probability": eos_probability,
                "eos_rank": eos_rank,
                "chosen_token_id": next_token,
                "chosen_token": tokenizer.id_to_token(next_token),
                "top_tokens": top_tokens,
            })
            input_ids = torch.cat(
                [input_ids, torch.tensor([[next_token]], dtype=torch.long)], dim=1
            )
            if next_token == eos_id:
                stop_reason = "eos"
                break

    generated = tokenizer.decode(input_ids[0].tolist(), skip_special_tokens=True)
    return {
        "prompt": prompt,
        "prompt_token_count": len(encoded.ids),
        "prompt_round_trip": prompt_round_trip,
        "prompt_round_trip_exact": prompt_round_trip == prompt,
        "generated_token_count": input_ids.shape[1] - initial_length,
        "stop_reason": stop_reason,
        "generated_code": generated,
        "steps": steps,
    }


def load_checkpoint(path, tokenizer):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = PythonMindModel(
        vocab_size=checkpoint["vocab_size"],
        embedding_dim=checkpoint["embedding_dim"],
        num_heads=checkpoint["num_heads"],
        num_layers=checkpoint["num_layers"],
        max_seq_length=checkpoint["max_seq_length"],
        dropout=0.0,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def diagnose_checkpoint(checkpoint_path, tokenizer, tasks, max_new_tokens):
    model = load_checkpoint(checkpoint_path, tokenizer)
    eos_id = tokenizer.token_to_id("[EOS]")
    if eos_id is None:
        raise ValueError("Tokenizer does not contain [EOS].")

    task_results = []
    for task in tasks:
        task_result = {"task_id": task["task_id"], "modes": {}}
        for mode in ("name_only", "full_signature"):
            prompt = build_prompt(task, mode)
            task_result["modes"][mode] = trace_generation(
                model, tokenizer, prompt, eos_id, max_new_tokens
            )
        task_results.append(task_result)

    all_runs = [
        run
        for task in task_results
        for run in task["modes"].values()
    ]
    eos_runs = [run for run in all_runs if run["stop_reason"] == "eos"]
    first_step_eos = sum(
        run["steps"] and run["steps"][0]["chosen_token_id"] == eos_id
        for run in all_runs
    )
    return {
        "checkpoint": str(checkpoint_path),
        "task_count": len(tasks),
        "generation_count": len(all_runs),
        "eos_stops": len(eos_runs),
        "first_step_eos_stops": first_step_eos,
        "average_generated_tokens": (
            sum(run["generated_token_count"] for run in all_runs) / len(all_runs)
        ),
        "prompt_round_trip_mismatches": sum(
            not run["prompt_round_trip_exact"] for run in all_runs
        ),
        "tasks": task_results,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Trace EOS probability and prompt tokenization for PythonMind checkpoints."
    )
    parser.add_argument("--checkpoint-e", required=True)
    parser.add_argument("--checkpoint-f", required=True)
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    parser.add_argument("--benchmark", default=str(DEFAULT_BENCHMARK))
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--report", default="reports/generation_diagnostics_v1.json")
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 512:
        parser.error("--max-new-tokens must be between 1 and 512")

    _, tasks = load_tasks(args.benchmark)
    tokenizer = Tokenizer.from_file(args.tokenizer)
    report = {
        "benchmark": "PythonMind Generation Diagnostics",
        "version": "1.0",
        "max_new_tokens": args.max_new_tokens,
        "tokenizer": args.tokenizer,
        "config_e": diagnose_checkpoint(
            args.checkpoint_e, tokenizer, tasks, args.max_new_tokens
        ),
        "config_f": diagnose_checkpoint(
            args.checkpoint_f, tokenizer, tasks, args.max_new_tokens
        ),
    }
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for key in ("config_e", "config_f"):
        item = report[key]
        print(
            f"{key}: EOS {item['eos_stops']}/{item['generation_count']}, "
            f"first-step EOS {item['first_step_eos_stops']}, "
            f"avg generated tokens {item['average_generated_tokens']:.2f}, "
            f"prompt round-trip mismatches {item['prompt_round_trip_mismatches']}"
        )
    print(f"Detailed trace saved to: {output.resolve()}")


if __name__ == "__main__":
    main()

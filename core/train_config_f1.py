"""Config F.1: prompt-conditioned completion training on the targeted corpus.

Unlike Config E/F, loss is applied only to tokens after an explicit prompt.
Each function contributes one name-only example and three full-signature examples when
the tokenizer preserves the exact prefix tokenization used at inference.
"""
import ast
import csv
import json
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, TensorDataset

from core.model import PythonMindModel


ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "python_train_targeted_split.txt"
VALIDATION_PATH = ROOT / "data" / "python_validation_targeted.txt"
TOKENIZER_PATH = ROOT / "tokenizer" / "pythonmind_targeted_bpe.json"
CHECKPOINT_PATH = ROOT / "checkpoints" / "pythonmind_config_f1.pt"
HISTORY_PATH = ROOT / "reports" / "config_f1_training_history.csv"
AUDIT_PATH = ROOT / "reports" / "config_f1_data_audit.json"

BLOCK_SIZE = 128
BATCH_SIZE = 4
MAX_EPOCHS = 100
LEARNING_RATE = 0.0003
MIN_LEARNING_RATE = 0.00001
WEIGHT_DECAY = 0.01
DROPOUT = 0.10
GRADIENT_CLIP = 1.0
EMBEDDING_DIM = 64
NUM_HEADS = 4
NUM_LAYERS = 2
RANDOM_SEED = 42
EXPECTED_TRAIN_FUNCTIONS = 173
EXPECTED_VALIDATION_FUNCTIONS = 43
EARLY_STOPPING_PATIENCE = 12
MIN_IMPROVEMENT = 0.0001
SCHEDULER_PATIENCE = 3


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def extract_functions(path):
    source = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    functions = []

    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        function_source = ast.get_source_segment(source, node)
        if not function_source or not node.body:
            continue

        first_body_line = node.body[0].lineno
        if first_body_line <= node.lineno:
            # One-line suites cannot provide a body-only signature prompt.
            continue

        start = node.lineno - 1
        header_end = first_body_line - 1
        signature_prompt = "".join(lines[start:header_end])
        if not signature_prompt.endswith("\n"):
            continue

        opening_paren = function_source.find("(")
        if opening_paren < 0:
            continue
        name_prompt = function_source[: opening_paren + 1]

        if not function_source.startswith(name_prompt):
            continue
        if not function_source.startswith(signature_prompt):
            continue

        functions.append({
            "name": node.name,
            "source": function_source,
            "name_prompt": name_prompt,
            "signature_prompt": signature_prompt,
            "ast": ast.dump(node, include_attributes=False),
        })

    if not functions:
        raise ValueError(f"No promptable top-level functions found in {path}")
    return functions


def audit_splits(train_functions, validation_functions):
    train_names = [item["name"] for item in train_functions]
    validation_names = [item["name"] for item in validation_functions]
    if len(train_names) != len(set(train_names)):
        raise ValueError("Duplicate function names found in Config F.1 training split")
    if len(validation_names) != len(set(validation_names)):
        raise ValueError("Duplicate function names found in Config F.1 validation split")

    train_asts = {item["ast"] for item in train_functions}
    validation_asts = {item["ast"] for item in validation_functions}
    name_overlap = sorted(set(train_names) & set(validation_names))
    ast_overlap = sorted(train_asts & validation_asts)
    if name_overlap or ast_overlap:
        raise ValueError(
            f"Train/validation leakage: names={name_overlap}, identical ASTs={len(ast_overlap)}"
        )

    return {
        "training_function_count": len(train_functions),
        "validation_function_count": len(validation_functions),
        "train_validation_name_overlap": name_overlap,
        "train_validation_identical_ast_count": len(ast_overlap),
    }


def encode_prompted_samples(functions, tokenizer, split_name, emphasize_full_signature=False):
    eos_id = tokenizer.token_to_id("[EOS]")
    pad_id = tokenizer.token_to_id("[PAD]")
    if eos_id is None or pad_id is None:
        raise ValueError("Tokenizer must contain [EOS] and [PAD]")

    input_rows = []
    target_rows = []
    prompt_counts = {"name_only": 0, "full_signature": 0}
    skipped_boundary = {"name_only": 0, "full_signature": 0}
    max_sequence_tokens = 0

    for function in functions:
        source = function["source"]
        full_ids = tokenizer.encode(source).ids
        if not full_ids:
            continue

        for prompt_type in ("name_only", "full_signature"):
            prompt_key = "name_prompt" if prompt_type == "name_only" else "signature_prompt"
            prompt = function[prompt_key]
            if not source.startswith(prompt):
                raise ValueError(f"{function['name']}: prompt is not a source prefix")

            prompt_ids = tokenizer.encode(prompt).ids
            # Training context must be identical to encoding the prompt at inference.
            if not prompt_ids or full_ids[:len(prompt_ids)] != prompt_ids:
                skipped_boundary[prompt_type] += 1
                continue

            sequence = full_ids + [eos_id]
            if len(sequence) - 1 > BLOCK_SIZE:
                raise ValueError(
                    f"{split_name} function {function['name']} needs "
                    f"{len(sequence) - 1} input tokens; limit is {BLOCK_SIZE}"
                )

            input_ids = sequence[:-1]
            target_ids = sequence[1:]
            # target index j predicts sequence token j+1. Mask every target
            # that belongs to the prompt; the first completion token remains.
            prompt_target_count = max(0, len(prompt_ids) - 1)
            target_ids[:prompt_target_count] = [-100] * prompt_target_count

            if all(token == -100 for token in target_ids):
                continue

            padding = BLOCK_SIZE - len(input_ids)
            repeat_count = 3 if (emphasize_full_signature and prompt_type == "full_signature") else 1
            for _ in range(repeat_count):
                input_rows.append(input_ids + [pad_id] * padding)
                target_rows.append(target_ids + [-100] * padding)
                prompt_counts[prompt_type] += 1
            max_sequence_tokens = max(max_sequence_tokens, len(input_ids))

    if not input_rows:
        raise ValueError(f"No usable prompt-completion examples in {split_name}")

    dataset = TensorDataset(
        torch.tensor(input_rows, dtype=torch.long),
        torch.tensor(target_rows, dtype=torch.long),
    )
    return dataset, {
        "prompt_example_counts": prompt_counts,
        "skipped_token_boundary_mismatches": skipped_boundary,
        "total_examples": len(input_rows),
        "maximum_input_tokens": max_sequence_tokens,
    }


def run_epoch(model, loader, loss_function, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0

    for input_ids, target_ids in loader:
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(input_ids)
            loss_sum = loss_function(
                logits.reshape(-1, logits.size(-1)),
                target_ids.reshape(-1),
            )
            valid = target_ids != -100
            valid_tokens = int(valid.sum().item())
            if valid_tokens == 0:
                continue
            loss = loss_sum / valid_tokens
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRADIENT_CLIP)
                optimizer.step()

        predictions = logits.argmax(dim=-1)
        total_correct += int(((predictions == target_ids) & valid).sum().item())
        total_loss += float(loss_sum.item())
        total_tokens += valid_tokens

    if total_tokens == 0:
        raise ValueError("No completion targets were available")
    return total_loss / total_tokens, total_correct / total_tokens * 100.0


def save_checkpoint(model, vocab_size, epoch, train_metrics, val_metrics, train_count, val_count, lr):
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "vocab_size": vocab_size,
        "embedding_dim": EMBEDDING_DIM,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "max_seq_length": BLOCK_SIZE,
        "block_size": BLOCK_SIZE,
        "epoch": epoch,
        "training_loss": train_metrics[0],
        "training_accuracy": train_metrics[1],
        "validation_loss": val_metrics[0],
        "validation_accuracy": val_metrics[1],
        "training_functions": train_count,
        "validation_functions": val_count,
        "random_seed": RANDOM_SEED,
        "learning_rate": LEARNING_RATE,
        "current_learning_rate": lr,
        "weight_decay": WEIGHT_DECAY,
        "dropout": DROPOUT,
        "prompt_objective": "completion_only",
        "prompt_variants": ["name_only", "full_signature"],
        "experiment": "config_f1_prompt_conditioned_completion",
    }, CHECKPOINT_PATH)


def train():
    set_seed(RANDOM_SEED)
    tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
    vocab_size = tokenizer.get_vocab_size()

    train_functions = extract_functions(TRAIN_PATH)
    validation_functions = extract_functions(VALIDATION_PATH)
    if len(train_functions) != EXPECTED_TRAIN_FUNCTIONS:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_FUNCTIONS} train functions, got {len(train_functions)}"
        )
    if len(validation_functions) != EXPECTED_VALIDATION_FUNCTIONS:
        raise ValueError(
            f"Expected {EXPECTED_VALIDATION_FUNCTIONS} validation functions, got {len(validation_functions)}"
        )

    audit = audit_splits(train_functions, validation_functions)
    train_dataset, train_stats = encode_prompted_samples(
        train_functions, tokenizer, "training", emphasize_full_signature=True
    )
    validation_dataset, validation_stats = encode_prompted_samples(
        validation_functions, tokenizer, "validation"
    )
    audit["training_encoding"] = train_stats
    audit["validation_encoding"] = validation_stats
    audit["objective"] = "completion-only loss; training full-signature examples repeated 3x to prioritize body completion"
    audit["training_prompt_weights"] = {"name_only": 1, "full_signature": 3}
    audit["validation_prompt_weights"] = {"name_only": 1, "full_signature": 1}
    AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    validation_loader = DataLoader(validation_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model = PythonMindModel(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        max_seq_length=BLOCK_SIZE,
        dropout=DROPOUT,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=SCHEDULER_PATIENCE,
        min_lr=MIN_LEARNING_RATE,
    )
    loss_function = nn.CrossEntropyLoss(ignore_index=-100, reduction="sum")

    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_validation_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    with HISTORY_PATH.open("w", newline="", encoding="utf-8") as history_file:
        writer = csv.writer(history_file)
        writer.writerow([
            "epoch", "train_loss", "train_completion_accuracy",
            "validation_loss", "validation_completion_accuracy", "learning_rate",
        ])

        for epoch in range(1, MAX_EPOCHS + 1):
            train_metrics = run_epoch(model, train_loader, loss_function, optimizer)
            val_metrics = run_epoch(model, validation_loader, loss_function)
            scheduler.step(val_metrics[0])
            current_lr = optimizer.param_groups[0]["lr"]
            writer.writerow([epoch, *train_metrics, *val_metrics, current_lr])
            history_file.flush()

            if val_metrics[0] < best_validation_loss - MIN_IMPROVEMENT:
                best_validation_loss = val_metrics[0]
                best_epoch = epoch
                stale_epochs = 0
                save_checkpoint(
                    model, vocab_size, epoch, train_metrics, val_metrics,
                    len(train_functions), len(validation_functions), current_lr,
                )
            else:
                stale_epochs += 1

            if epoch == 1 or epoch % 5 == 0:
                print(
                    f"Epoch [{epoch}/{MAX_EPOCHS}] "
                    f"train completion loss={train_metrics[0]:.4f} "
                    f"acc={train_metrics[1]:.2f}% "
                    f"val completion loss={val_metrics[0]:.4f} "
                    f"acc={val_metrics[1]:.2f}% lr={current_lr:.6g}"
                )
            if stale_epochs >= EARLY_STOPPING_PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

    if best_epoch == 0:
        raise RuntimeError("Config F.1 did not save a best validation checkpoint")

    print("CONFIG F.1 COMPLETE")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation completion loss: {best_validation_loss:.4f}")
    print(f"Training examples: {train_stats['total_examples']}")
    print(f"Validation examples: {validation_stats['total_examples']}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    train()

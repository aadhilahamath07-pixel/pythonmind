"""Config F: regularized training on the existing targeted Python corpus.

This is an isolated experiment. It does not modify the model architecture,
tokenizer, datasets, or Config C/D/E training scripts.
"""
import ast
import os
import random

import torch
import torch.nn as nn
from tokenizers import Tokenizer
from torch.utils.data import DataLoader, TensorDataset

from core.experiment_history import append_epoch
from core.model import PythonMindModel


# ---------------------------------------------------------------------------
# Experiment configuration
# ---------------------------------------------------------------------------

TRAIN_PATH = "data/python_train_targeted_split.txt"
VALIDATION_PATH = "data/python_validation_targeted.txt"
TOKENIZER_PATH = "tokenizer/pythonmind_targeted_bpe.json"
CHECKPOINT_PATH = "checkpoints/pythonmind_config_f.pt"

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
MAX_SEQ_LENGTH = 128

SCHEDULER_FACTOR = 0.5
SCHEDULER_PATIENCE = 3
EARLY_STOPPING_PATIENCE = 12
MIN_IMPROVEMENT = 0.0001
RANDOM_SEED = 42

EXPECTED_TRAIN_FUNCTIONS = 173
EXPECTED_VALIDATION_FUNCTIONS = 43


def set_seed(seed):
    """Set Python and PyTorch RNG seeds for repeatable initialization/order."""
    random.seed(seed)
    torch.manual_seed(seed)


def prepare_dataset(file_path, tokenizer):
    """Convert each top-level function into a padded next-token example."""
    with open(file_path, "r", encoding="utf-8") as file:
        source = file.read()

    syntax_tree = ast.parse(source)
    examples = [
        ast.get_source_segment(source, node)
        for node in syntax_tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    examples = [example for example in examples if example]

    if not examples:
        raise ValueError(f"No functions found in {file_path}")

    eos_id = tokenizer.token_to_id("[EOS]")
    pad_id = tokenizer.token_to_id("[PAD]")
    if eos_id is None or pad_id is None:
        raise ValueError("Tokenizer is missing [EOS] or [PAD]")

    inputs = []
    targets = []

    for example in examples:
        token_ids = tokenizer.encode(example).ids + [eos_id]
        input_ids = token_ids[:-1]
        target_ids = token_ids[1:]

        if len(input_ids) > BLOCK_SIZE:
            raise ValueError(
                f"Function in {file_path} has {len(input_ids)} input tokens; "
                f"the Config F block size is {BLOCK_SIZE}."
            )

        padding = BLOCK_SIZE - len(input_ids)
        inputs.append(input_ids + [pad_id] * padding)
        targets.append(target_ids + [-100] * padding)

    dataset = TensorDataset(
        torch.tensor(inputs, dtype=torch.long),
        torch.tensor(targets, dtype=torch.long),
    )
    return dataset, len(examples)


def run_epoch(model, loader, loss_function, optimizer=None):
    """Run one token-weighted training or validation epoch."""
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
            valid_tokens = valid.sum().item()
            if valid_tokens == 0:
                continue

            loss = loss_sum / valid_tokens

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), GRADIENT_CLIP
                )
                optimizer.step()

        predictions = logits.argmax(dim=-1)
        total_correct += ((predictions == target_ids) & valid).sum().item()
        total_loss += loss_sum.item()
        total_tokens += valid_tokens

    if total_tokens == 0:
        raise ValueError("No valid target tokens found")

    return (
        total_loss / total_tokens,
        total_correct / total_tokens * 100.0,
    )


def save_checkpoint(model, path, metadata):
    """Save the best validation checkpoint with its full experiment settings."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "vocab_size": metadata["vocab_size"],
        "embedding_dim": EMBEDDING_DIM,
        "num_heads": NUM_HEADS,
        "num_layers": NUM_LAYERS,
        "max_seq_length": MAX_SEQ_LENGTH,
        "block_size": BLOCK_SIZE,
        **metadata,
    }
    torch.save(checkpoint, path)


def train():
    set_seed(RANDOM_SEED)

    tokenizer = Tokenizer.from_file(TOKENIZER_PATH)
    vocab_size = tokenizer.get_vocab_size()

    train_dataset, train_functions = prepare_dataset(TRAIN_PATH, tokenizer)
    validation_dataset, validation_functions = prepare_dataset(
        VALIDATION_PATH, tokenizer
    )

    if train_functions != EXPECTED_TRAIN_FUNCTIONS:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_FUNCTIONS} training functions, "
            f"found {train_functions}."
        )
    if validation_functions != EXPECTED_VALIDATION_FUNCTIONS:
        raise ValueError(
            f"Expected {EXPECTED_VALIDATION_FUNCTIONS} validation functions, "
            f"found {validation_functions}."
        )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    validation_loader = DataLoader(
        validation_dataset, batch_size=BATCH_SIZE, shuffle=False
    )

    model = PythonMindModel(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        max_seq_length=MAX_SEQ_LENGTH,
        dropout=DROPOUT,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=SCHEDULER_FACTOR,
        patience=SCHEDULER_PATIENCE,
        min_lr=MIN_LEARNING_RATE,
    )
    loss_function = nn.CrossEntropyLoss(
        ignore_index=-100,
        reduction="sum",
    )

    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    print("\n========== PYTHONMIND CONFIG F ==========")
    print(f"Training functions: {train_functions}")
    print(f"Validation functions: {validation_functions}")
    print(f"Vocabulary: {vocab_size}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Weight decay: {WEIGHT_DECAY}")
    print(f"Dropout: {DROPOUT}")
    print(f"Maximum epochs: {MAX_EPOCHS}")
    print(f"Scheduler: ReduceLROnPlateau (patience={SCHEDULER_PATIENCE})")
    print(f"Early stopping patience: {EARLY_STOPPING_PATIENCE}")
    print("Experiment: Regularized targeted-corpus training")
    print("=========================================\n")

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss, train_accuracy = run_epoch(
            model, train_loader, loss_function, optimizer
        )
        validation_loss, validation_accuracy = run_epoch(
            model, validation_loader, loss_function
        )

        scheduler.step(validation_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        append_epoch(
            "Config F",
            epoch,
            train_loss,
            train_accuracy,
            validation_loss,
            validation_accuracy,
        )

        improved = validation_loss < (
            best_validation_loss - MIN_IMPROVEMENT
        )
        if improved:
            best_validation_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            save_checkpoint(
                model,
                CHECKPOINT_PATH,
                {
                    "vocab_size": vocab_size,
                    "epoch": epoch,
                    "training_loss": train_loss,
                    "training_accuracy": train_accuracy,
                    "validation_loss": validation_loss,
                    "validation_accuracy": validation_accuracy,
                    "training_functions": train_functions,
                    "validation_functions": validation_functions,
                    "random_seed": RANDOM_SEED,
                    "learning_rate": LEARNING_RATE,
                    "current_learning_rate": current_lr,
                    "minimum_learning_rate": MIN_LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "dropout": DROPOUT,
                    "scheduler": "ReduceLROnPlateau",
                    "scheduler_factor": SCHEDULER_FACTOR,
                    "scheduler_patience": SCHEDULER_PATIENCE,
                    "early_stopping_patience": EARLY_STOPPING_PATIENCE,
                    "min_improvement": MIN_IMPROVEMENT,
                    "experiment": "regularized_targeted_training",
                },
            )
            print(f"Best checkpoint updated at epoch {epoch}.")
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 5 == 0:
            print(
                f"Epoch [{epoch}/{MAX_EPOCHS}] "
                f"Train Loss: {train_loss:.4f} "
                f"Train Acc: {train_accuracy:.2f}% "
                f"Val Loss: {validation_loss:.4f} "
                f"Val Acc: {validation_accuracy:.2f}% "
                f"LR: {current_lr:.6g}"
            )

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(
                "\nEarly stopping: validation loss did not improve "
                f"by {MIN_IMPROVEMENT} for "
                f"{EARLY_STOPPING_PATIENCE} consecutive epochs."
            )
            break

    if best_epoch == 0:
        raise RuntimeError("Config F did not produce a valid checkpoint.")

    print("\n========== CONFIG F COMPLETED ==========")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_validation_loss:.4f}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print("========================================")


if __name__ == "__main__":
    train()

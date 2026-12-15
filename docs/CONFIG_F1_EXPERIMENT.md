# Config F.1 — Targeted Completion Training

## Purpose

Config F.1 is a controlled follow-up to Config F. It changes the training objective to match the inference task: continue a Python function from a supplied prefix.

The original Config F predicts every token in a complete function, including the header. The unseen benchmark instead supplies either a partial function name or a complete signature. F.1 therefore masks prompt tokens from the loss and optimizes only the completion.

## Data and leakage controls

- Training split: `data/python_train_targeted_split.txt` (173 functions expected).
- Validation split: `data/python_validation_targeted.txt` (43 functions expected).
- Tokenizer: `tokenizer/pythonmind_targeted_bpe.json`.
- The benchmark tasks are not added to either split.
- Function-name and identical-AST overlap between train and validation is rejected.
- Prompt tokenization must exactly match the prefix of the full function tokenization; mismatches are counted and skipped.

## Training emphasis

Each training function creates:
- One name-only completion example.
- Three full-signature completion examples.

This deliberately emphasizes body generation from a known signature, because the previous benchmark results showed that complete-signature prompts were more reliable than name-only prompts. Validation remains balanced (one example per prompt type), so the validation report is not weighted to match the training oversampling.

The Transformer architecture, tokenizer, context length, optimizer family, learning-rate schedule, dropout, gradient clipping, and early-stopping policy remain aligned with the Config F/G recipe. This experiment isolates the targeted corpus and prompt weighting rather than claiming a new architecture.

## Evaluation

The same fixed unseen benchmark v1 is run against Config E, F, and F.1 with:
- The same tokenizer.
- The same 100-token generation budget.
- Name-only and full-signature prompt modes.
- Syntax parsing/compilation checks.
- Function execution and all benchmark test cases.

Primary success criteria are functional passes and execution passes. Completion-token accuracy and validation loss are diagnostics, not proof of code correctness.

## Limitations

A small corpus and a 64-dimensional, two-layer Transformer cannot be expected to guarantee correct programs. Passing syntax is necessary but not sufficient for functional correctness. Do not describe F.1 as an improvement unless the fixed unseen benchmark demonstrates it. The benchmark evaluator's AST restrictions are educational guardrails, not a secure sandbox.

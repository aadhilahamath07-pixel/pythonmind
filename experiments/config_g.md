# Config G — Prompt-conditioned completion training

## Research question

Does training directly on the two prompt formats used at inference improve code completion and functional correctness compared with whole-function next-token training?

## Changes from Config E/F

- Uses the broader existing combined split: 196 training functions and 49 validation functions.
- Creates two supervised views per function: a name-only prefix (for example, `def add(`) and a complete signature ending in a newline.
- Masks loss on prompt tokens. The model is optimized on the completion, including the function body and its terminal EOS token.
- Requires exact tokenizer-prefix alignment between training prompts and inference prompts; misaligned variants are counted and skipped rather than silently trained with a different context.
- Keeps the architecture, tokenizer, context length, and unseen benchmark fixed.
- Keeps Config E/F scripts and checkpoints unchanged.

## Why this objective

Config E/F trained on entire functions, so their loss included tokens that the model receives as context at inference. Config G isolates the continuation task and trains both prompt styles used by the benchmark. This does not guarantee better results; the unseen functional benchmark decides.

## Reproducible settings

- Model: 64-dimensional embeddings, 4 heads, 2 blocks
- Context: 128 tokens
- Batch size: 4
- AdamW: learning rate 0.0003, weight decay 0.01
- Dropout: 0.10
- Gradient clipping: 1.0
- ReduceLROnPlateau: factor 0.5, patience 3
- Early stopping: 12 epochs without validation-loss improvement
- Seed: 42

## Outputs

- `checkpoints/pythonmind_config_g.pt`
- `reports/config_g_training_history.csv`
- `reports/config_g_data_audit.json`
- `reports/config_g_benchmark_v1.json`

## Acceptance criteria

A lower completion loss is useful but not sufficient. Compare Config G with E and F on the identical 12-task unseen benchmark. Report syntax validity, execution success, functional correctness, EOS stops, and generated lengths. Do not claim a model improvement unless functional correctness improves without benchmark leakage.

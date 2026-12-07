# PYTHONMIND — Development Roadmap

This roadmap tracks repository implementation, not learning topics alone. A task is complete only when the implementation or evidence exists and has been checked.

## Phase 1 — Foundations and model implementation

- [x] Tokenizer training, vocabulary, special tokens, encode/decode
- [x] Token and positional embedding layers
- [x] Query, key, and value projections
- [x] Scaled dot-product causal self-attention
- [x] Multi-head attention
- [x] Feed-forward blocks, residual connections, and layer normalization
- [x] Compact decoder-only Transformer implementation
- [x] Autoregressive greedy generation

## Phase 2 — Data and baseline experiments

- [x] Prepare Python training and validation corpora
- [x] Create reproducible train/validation split scripts
- [x] Train baseline and targeted-data experiments
- [x] Record multiple experiment configurations and checkpoints
- [x] Add validation and unseen-task evaluation scripts
- [x] Add diagnostic scripts for token and generation failures

## Phase 3 — Reliability and generalization

- [ ] Add automated unit tests for model shapes, causal masking, tokenizer round trips, and checkpoint loading
- [ ] Establish one canonical evaluation command and machine-readable result format
- [ ] Expand unseen tests with multiple cases per task and edge cases
- [ ] Add execution timeouts and a genuinely isolated environment for functional tests
- [ ] Compare experiments on identical splits and report syntax and functional pass rates
- [ ] Improve dataset diversity and audit near-duplicate examples
- [ ] Run controlled regularization and optimization experiments

## Phase 4 — PythonMind Pro research track

- [x] Review compact pretrained code models and their licenses
- [x] Record model and dataset provenance
- [x] Integrate a 0.5B pretrained code model as the usable default
- [ ] Add a reproducible Pro accuracy report
- [ ] Establish a baseline before any fine-tuning
- [ ] Evaluate parameter-efficient fine-tuning such as LoRA
- [ ] Compare the adapted model with its unmodified baseline

## Phase 5 — Product and demonstration

- [ ] Build a stable inference interface and FastAPI endpoints
- [ ] Build a React user interface
- [ ] Add code explanation and debugging workflows
- [ ] Add safe, isolated Python execution
- [ ] Measure latency, throughput, model size, and target-hardware requirements
- [ ] Prepare setup instructions and a reproducible offline-capable demo
- [ ] Verify every public project claim against code and recorded results

## Current priority

The immediate priority is **reliable evaluation and generalization**, not simply training for more epochs. The existing experiments show that training-set fit alone is not a useful success criterion.

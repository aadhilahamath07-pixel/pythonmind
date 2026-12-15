# PythonMind — System Architecture

## 1. System overview

PythonMind currently combines an educational from-scratch language-model implementation with a practical assistant interface backed by a compact pretrained code model. These are separate model tracks and their results must not be conflated.

## 2. Model tracks

### PythonMind Core — from-scratch research model

Core is a decoder-only Transformer implemented in PyTorch.

- Token embeddings and learned positional embeddings
- Configurable Transformer stack (current default: 2 blocks)
- Multi-head causal self-attention (current default: 4 heads, embedding width 64)
- Joint Q/K/V projection, causal mask, scaled dot-product attention and output projection
- Pre-LayerNorm sublayers with residual additions
- Feed-forward network with an intermediate width of 4 × the embedding width and GELU activation
- Final LayerNorm and vocabulary projection for next-token logits

The defaults are configuration values, not a claim that every saved experiment used identical settings. Tokenizer vocabulary and checkpoints are experiment-specific. Core checkpoints remain experimental; recorded runs show a generalization gap and Config E demonstrates overfitting.

### PythonMind Pro — pretrained model integration

Pro integrates `Qwen/Qwen2.5-Coder-0.5B-Instruct` through the Transformers ecosystem. It is a third-party pretrained model, not a model trained from scratch by PythonMind. Its provenance and license are documented separately. Pro is the recommended assistant model in the current Streamlit application.

## 3. Inference path

`Prompt → model-specific tokenizer → token IDs → model → logits / decoding → generated text`

The shared inference layer resolves a model specification, loads the matching tokenizer and model, and applies generation settings. Core requires a compatible experiment checkpoint and tokenizer; Pro loads the pretrained model and its tokenizer.

## 4. Application entry points

- **Streamlit UI:** `app.py` provides the chat interface, model selector, generation controls and conversation display. It loads the inference engine on CPU.
- **FastAPI service:** `api.py` exposes `GET /health`, `GET /models` and `POST /generate`. Requests are validated and responses include an experimental-output warning.
- **Shared inference layer:** `core/inference.py` contains model specifications, loading and generation routing.
- **Command line:** `core/cli.py` provides command-line generation.

The current user interface is Streamlit. A React frontend remains a possible future direction, not part of the current implementation.

## 5. Evaluation and safety boundaries

The repository distinguishes next-token validation metrics from generation quality:

- Validation loss and token accuracy measure next-token prediction on held-out sequences.
- Syntax validity measures whether generated text parses as Python.
- Functional correctness measures whether generated functions pass defined test cases.

These measurements are not interchangeable. Existing experiment summaries are aggregate recorded snapshots, not complete learning curves or broad benchmark results.

Generated code is returned as text by the API; the API does not execute it. Existing evaluator guardrails are not a security sandbox. Arbitrary generated or user-supplied code must not be executed on the host or exposed through a public service without genuine OS/container isolation, strict resource limits, filesystem and network controls, and timeouts.

## 6. Planned architecture work

See the [development roadmap](ROADMAP.md). Current priorities are reproducible evaluation, broader unseen-task coverage, improved generalization, and a genuinely isolated environment for any future code execution feature.

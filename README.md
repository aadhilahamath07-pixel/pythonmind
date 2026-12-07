# PYTHONMIND

> An experimental Python-specialized Small Language Model (SLM) and AI programming assistant research project.

PythonMind is being developed in two clearly separated tracks:

- **PythonMind Core:** a small decoder-only Transformer implemented in PyTorch from scratch for learning and controlled experiments.
- **PythonMind Pro (planned):** a practical assistant track that may adapt a compact pretrained code model. Any selected model, training data, and license will be documented before integration.

The Core model is an experimental research baseline, not yet a reliable general-purpose Python coding assistant.

## Current implementation

The repository currently includes:

- A custom decoder-only Transformer with token and positional embeddings.
- Multi-head causal self-attention, feed-forward blocks, residual connections, and layer normalization.
- BPE tokenizer training and saved tokenizer artifacts.
- Dataset preparation, train/validation splits, and training scripts.
- Baseline, combined-data, targeted-data, and Config C/D/E experiment scripts and checkpoints.
- Generation, validation-loss evaluation, unseen-task evaluation, and diagnostic scripts.

The current small-scale experiments exposed a substantial generalization gap: the model can fit parts of its training corpus but does not yet consistently generate syntactically and functionally correct code for unseen prompts. See [the development roadmap](docs/ROADMAP.md) and [architecture notes](docs/architecture.md).

## Architecture

`Prompt → Tokenizer → Token IDs → Embeddings → Transformer → Logits → Decoding → Generated text`

The Core model uses a compact decoder-only Transformer. The current experimental configuration has used an embedding dimension of 64, four attention heads, two Transformer blocks, and a vocabulary of up to 800 tokens. Exact settings are stored with individual experiment scripts and checkpoints; do not assume every checkpoint uses identical settings.

## Repository structure

```text
pythonmind/
├── core/           # Model, training, generation, evaluation, diagnostics
├── tokenizer/      # Tokenizer implementations and saved tokenizer files
├── data/           # Training, validation, and unseen-test datasets
├── checkpoints/    # Experimental model checkpoints
├── docs/           # Architecture and roadmap
├── requirements.txt
└── README.md
```

## Running the current code

Install dependencies in a virtual environment. Install a PyTorch build suitable for your machine from the official PyTorch instructions, then install the remaining project dependencies:

```bash
pip install -r requirements.txt
```

Run commands from the repository root so the relative data and tokenizer paths resolve correctly. For example:

```bash
py -3.12 -m core.cli "Write a Python function that reverses a string."
py -3.12 -m core.cli "Write a palindrome function." --model pro --seed 42
py -3.12 -m core.evaluate_unseen
```

To start the local inference API:

```bash
py -3.12 -m uvicorn api:app --host 127.0.0.1 --port 8000
```

`GET /health` checks availability, `GET /models` lists checkpoints, and `POST /generate`
accepts a JSON prompt and generation settings. This API does not execute model output.

To start the Streamlit chat interface:

```bash
py -3.12 -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

The default `pro` model is `Qwen/Qwen2.5-Coder-0.5B-Instruct`, an Apache-2.0 licensed
0.5B pretrained code model. Its weights are downloaded automatically by Hugging Face
Transformers on first use and cached locally. The original from-scratch checkpoints remain
available through names such as `core`, `config-c`, `config-d`, and `config-e`.

Training scripts are experiment-specific. Read the configuration constants and dataset paths in a script before running it; training can overwrite its configured checkpoint.

## Evaluation principles

We distinguish between:

- **Validation token loss/accuracy:** next-token prediction on a held-out validation split.
- **Syntax validity:** whether generated output parses as Python.
- **Functional correctness:** whether generated functions pass the corresponding test cases.

These metrics are not interchangeable. A high training token accuracy does not establish that generated programs work. Unseen-task results are currently based on a small diagnostic set and should not be presented as a broad benchmark.

Generated code is untrusted. The current experimental evaluator is intended only for the repository's controlled test examples. Do not expose it as a public code-execution service or run arbitrary user-generated code on a host machine. A production execution feature requires a properly isolated sandbox with resource and time limits.

## Planned work

- Improve reproducible evaluation and broaden the unseen-task test set.
- Improve dataset diversity and reduce memorization.
- Compare controlled training configurations using the same splits and metrics.
- Evaluate compact pretrained code models separately for the planned Pro track.
- Build an inference API and user interface only after the model behavior is sufficiently characterized.
- Document hardware, latency, model size, and functional test results.

## Responsible use

PythonMind is an educational and experimental project. Model outputs can be incorrect or insecure; review and test generated code before using it. Third-party model and dataset licenses must be checked and attributed before use.

## Author

Developed as an independent AI/ML learning project.

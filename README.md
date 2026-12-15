<div align="center">

# PYTHONMIND

**A Python coding assistant · Transformer research · Compact code-model integration**

<p>
  <a href="https://python34aadhil.streamlit.app/"><strong>OPEN LIVE DEMO ↗</strong></a>
  &nbsp;·&nbsp;
  <a href="docs/architecture.md">SYSTEM ARCHITECTURE</a>
  &nbsp;·&nbsp;
  <a href="docs/ROADMAP.md">DEVELOPMENT ROADMAP</a>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12"/>
  <img src="https://img.shields.io/badge/PyTorch-Transformer%20Core-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch Transformer Core"/>
  <img src="https://img.shields.io/badge/Models-Core%20%2B%20Pro-12B886?style=flat-square" alt="Two model tracks"/>
  <img src="https://img.shields.io/github/license/aadhilahamath07-pixel/pythonmind?style=flat-square" alt="Repository license"/>
</p>

</div>

> An experimental coding assistant with two deliberately separate tracks: a decoder-only Transformer built from scratch, and an integrated compact pretrained code model.

| **PYTHONMIND CORE** | **PYTHONMIND PRO** |
|:---|:---|
| PyTorch decoder-only Transformer implemented from scratch. | Integrated `Qwen/Qwen2.5-Coder-0.5B-Instruct` (Apache-2.0). |
| Built for learning, architecture experiments and controlled evaluation. | Pretrained third-party model used as the recommended assistant. |
| Experimental checkpoints; not a reliable general-purpose coding model. | Not trained from scratch by PythonMind. |

**Repository navigation** · [Implementation](#current-implementation) · [Architecture](#architecture) · [Experiments](#experiment-results) · [Tests](#quality-checks) · [Setup](#run-locally-on-windows-command-prompt) · [Evaluation](#evaluation-principles) · [Roadmap](#planned-work)

---

## Current implementation

The repository includes:

- A custom decoder-only Transformer with token and positional embeddings.
- Multi-head causal self-attention, feed-forward blocks, residual connections, and layer normalization.
- BPE tokenizer training and saved tokenizer artifacts.
- Dataset preparation, train/validation splits, and training scripts.
- Baseline, combined-data, targeted-data, and Config C/D/E experiment scripts and checkpoints.
- Generation, validation-loss evaluation, unseen-task evaluation, and diagnostic scripts.
- A Streamlit chat interface, command-line generation tool, and FastAPI inference endpoints.

The current small-scale experiments exposed a substantial generalization gap: the model can fit parts of its training corpus but does not yet consistently generate syntactically and functionally correct code for unseen prompts. See [the development roadmap](docs/ROADMAP.md) and [architecture notes](docs/architecture.md).

## Architecture

### PythonMind Core — Transformer internals

The Core track is a from-scratch educational decoder-only Transformer. This visual shows the conceptual path from input text through tokenization, embeddings, decoder blocks, and autoregressive generation.

<p align="center">
  <img src="docs/visuals/pythonmind-transformer.svg" alt="Detailed PythonMind Transformer architecture" width="100%"/>
</p>

### Causal self-attention — why future tokens are masked

At each sequence position, causal attention permits access to the current and earlier tokens, but not future tokens. The matrix below is an illustrative mask, not a measured attention-weight heatmap.

<p align="center">
  <img src="docs/visuals/causal-attention.svg" alt="Illustration of causal self-attention mask" width="100%"/>
</p>

### Multi-head attention — tensor-level view

The implementation projects the 64-wide input into packed Q/K/V vectors, splits each into four 16-dimensional heads, applies a causal mask, concatenates the head outputs, and projects back to 64 dimensions. This is an implementation-grounded dataflow diagram; head colors do not imply learned semantic roles.

<p align="center">
  <img src="docs/visuals/multi-head-attention.svg" alt="PythonMind four-head causal attention tensor flow" width="100%"/>
</p>

### Application architecture — Core and Pro remain separate

The Streamlit UI and FastAPI service are separate entry points into the shared inference layer. Model selection then routes to either the experimental from-scratch Core checkpoint or the pretrained Pro model. Generated code is returned as text; the API does not execute it.

<p align="center">
  <img src="docs/visuals/application-architecture.svg" alt="PythonMind application architecture showing UI, API, inference layer and distinct Core and Pro tracks" width="100%"/>
</p>


### Experiment results — recorded training evidence

The current experiment dashboard summarizes the available Config C, D and E snapshots. These are aggregate recorded metrics, **not reconstructed epoch-by-epoch curves**. Config E's two snapshots show a clear overfitting pattern: training loss falls while validation loss rises.

<p align="center">
  <img src="docs/visuals/experiment-dashboard.svg" alt="PythonMind Config C, D and E aggregate experiment dashboard" width="100%"/>
</p>

See the [full experiment analysis](docs/EXPERIMENT_RESULTS.md), [standalone Config E overfitting analysis](docs/visuals/overfitting-analysis.svg), and [machine-readable aggregate metrics](reports/experiment-summary.csv). The Config C, D and E training scripts now append every completed epoch to experiment-specific CSV files under `reports/` when those experiments are run again.

### Inference flow

`Prompt → Tokenizer → Token IDs → Embeddings → Transformer → Logits → Decoding → Generated text`

The application keeps two model tracks distinct:

- **PythonMind Core:** compact decoder-only Transformer implemented in PyTorch from scratch for learning and controlled experiments.
- **PythonMind Pro:** integrated pretrained code model, `Qwen/Qwen2.5-Coder-0.5B-Instruct`; it is not a model trained from scratch by PythonMind.


## Repository structure

```text
pythonmind/
├── core/           # Model, training, generation, evaluation, diagnostics
├── tokenizer/      # Tokenizer implementations and saved tokenizer files
├── data/           # Training, validation, and unseen-test datasets
├── checkpoints/    # Experimental model checkpoints
├── docs/           # Architecture and roadmap
├── app.py          # Streamlit chat application
├── api.py          # FastAPI inference service
├── requirements.txt
└── README.md
```

## Run locally on Windows (Command Prompt)

These steps use **Command Prompt (`cmd.exe`)**. Install Git and Python 3.12 first, and confirm the Python launcher command `py` is available.

### 1. Clone the repository

```cmd
git clone https://github.com/aadhilahamath07-pixel/pythonmind.git
cd pythonmind
```

### 2. Create and activate a virtual environment

```cmd
py -3.12 -m venv .venv
call .venv\Scripts\activate.bat
```

When activated, `(.venv)` appears at the start of the command prompt.

### 3. Install dependencies

```cmd
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PyTorch installation fails for your Windows setup or hardware, use the [official PyTorch install selector](https://pytorch.org/get-started/locally/) to install the appropriate build, then rerun the requirements command.

### 4. Start the chat app

```cmd
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`. On the first request using PythonMind Pro, Transformers downloads the pretrained model, so an internet connection is required for that first download. Later runs use the local cache.

### Optional: run the API

Open another Command Prompt, go to the `pythonmind` folder, and activate the virtual environment before running:

```cmd
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` to try the API. `GET /health` checks availability, `GET /models` lists available models, and `POST /generate` accepts prompts and generation settings. The API does not execute generated code.

### Optional: use the command line

```cmd
python -m core.cli "Write a Python function that reverses a string." --model pro
```

Run commands from the repository root. The chat app uses the pretrained `pro` model by default. From-scratch experimental checkpoints are available through names such as `core`, `config-c`, `config-d`, and `config-e`.

Training scripts are experiment-specific. Read the configuration constants and dataset paths in a script before running it; training can overwrite its configured checkpoint.

## Quality checks

Run the automated CPU-friendly test suite from the repository root:

```cmd
python -m pip install pytest torch tokenizers
python -m pytest -q
```

The tests cover:
- Transformer output dimensions, context-length boundaries, finite outputs, and gradient flow.
- Causal attention behavior and attention-block configuration.
- Loading all saved BPE tokenizer artifacts, required special-token IDs, and Python-source round trips.
- Checkpoint loading, evaluation mode, missing files, and checkpoint/tokenizer vocabulary mismatches.
- Benchmark task integrity, prompt construction, syntax validation, and controlled functional checks.

GitHub Actions runs the test suite on pushes to `main` and pull requests targeting `main`. The workflow also runs the existing Config E benchmark prompt comparison as a separate CI step.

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
- Evaluate compact pretrained code models separately from the Core track.
- Improve the inference API and user interface as model behavior is characterized.
- Document hardware, latency, model size, and functional test results.

## Responsible use

PythonMind is an educational and experimental project. Model outputs can be incorrect or insecure; review and test generated code before using it. Third-party model and dataset licenses must be checked and attributed before use.

## Author

Developed as an independent AI/ML learning project.

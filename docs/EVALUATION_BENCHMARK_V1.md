# PythonMind Evaluation Benchmark v1

## Purpose

This fixed benchmark measures whether PythonMind can generate small Python
functions for prompts that are separate from its training files. It reports
three different outcomes:

1. **Syntax validity:** the output parses and matches the benchmark's accepted
   one-function format.
2. **Execution success:** the generated function runs on every test case
   without raising an exception.
3. **Functional correctness:** every returned value matches the expected value
   on every test case.

A task passes a metric only when all of its cases pass that metric. The report
also includes the generated code and error details for diagnosis.

## Task coverage

The initial set contains 12 tasks across arithmetic, conditions, strings,
lists, loops, search, and sorting. Each task has multiple input/output cases.

The data lives in `benchmarks/v1/tasks.json`, not in the model's training
directory. Keeping files separate reduces accidental leakage, but does not
prove that a task is absent from the training corpus. Before calling the set
strictly held out, compare prompts and task logic against every training and
validation file and record the audit.

## Run

From the repository root, use a checkpoint and tokenizer that belong to the
same experiment:

```bash
python -m core.evaluate_benchmark --checkpoint checkpoints/pythonmind_config_e.pt
```

You can choose a different checkpoint, tokenizer, benchmark file, token limit,
or report path:

```bash
python -m core.evaluate_benchmark --checkpoint checkpoints/pythonmind_config_e.pt --tokenizer tokenizer/pythonmind_bpe.json --max-new-tokens 100 --report reports/config_e_v1.json
```

The default report filename is `benchmark_report.json`.

## Comparing experiments

Run every checkpoint against the exact same benchmark version and settings.
Record the checkpoint filename, benchmark version, tokenizer, generation
token limit, and all three rates. Do not compare runs that use different task
sets or materially different generation settings as if they were controlled
experiments.

A validation token accuracy is not the same as functional correctness.
Report all three benchmark metrics; do not use syntax validity alone to claim
that generated programs work.

## Execution limitations

The evaluator accepts only a restricted AST subset, rejects imports,
attributes, and unapproved function calls, and supplies a limited builtins
dictionary. These checks are educational guardrails, **not a security
sandbox**. Do not use this evaluator to run arbitrary user-submitted code or
untrusted model outputs on a machine containing sensitive data. A public
code-execution service requires a dedicated OS/container sandbox with strict
resource, filesystem, network, and time limits.

## Versioning

Treat v1 tasks as fixed once results are published. Add future tasks under a
new benchmark version rather than silently changing v1. Keep benchmark files
out of training and validation datasets.

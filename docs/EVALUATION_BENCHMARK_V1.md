# PythonMind Evaluation Benchmark v1

## Purpose

This fixed benchmark measures whether PythonMind can generate small Python
functions for prompts kept separate from the model's training files. It reports:

1. **Syntax validity:** whether the generated output parses as Python.
2. **Execution success:** whether the function is accepted by the evaluator and
   runs on every test case without raising an exception.
3. **Functional correctness:** whether every returned value matches the expected
   value on every test case.

A task passes a metric only when all of its cases pass that metric. The report
includes generated code and error details for diagnosis. Syntactically valid
code rejected by the evaluator's restricted policy still counts as syntax-valid,
but not as an execution pass.

## Task coverage

The initial set contains 12 candidate tasks across arithmetic, conditions,
strings, lists, sequences, search, and interval merging. Each task has multiple
input/output cases. A CI test checks that benchmark function names do not
exactly match names in repository training/validation text files; this does not
prove semantic novelty, so inspect near-duplicate task logic as well.

The data lives in `benchmarks/v1/tasks.json`, not in the model's training
directory. This separation reduces accidental leakage, but does not prove that
a task is absent from the training corpus. Before calling the set strictly held
out, compare prompts and task logic against every training and validation file
and record that audit.

## Run

From the repository root, use a checkpoint and tokenizer from the same
experiment:

```bash
python -m core.evaluate_benchmark --checkpoint checkpoints/pythonmind_config_e.pt --tokenizer tokenizer/pythonmind_targeted_bpe.json
```

Choose a different checkpoint, tokenizer, token limit, or report path with:

```bash
python -m core.evaluate_benchmark --checkpoint checkpoints/pythonmind_config_e.pt --tokenizer tokenizer/pythonmind_targeted_bpe.json --max-new-tokens 100 --report reports/config_e_v1.json
```

The default report filename is `benchmark_report.json`.

## Comparing experiments

Run every checkpoint against the exact same benchmark version and settings.
Record checkpoint filename, benchmark version, tokenizer, generation token
limit, and all three rates. Do not compare runs with different task sets or
materially different generation settings as controlled experiments.

Validation token accuracy is not functional correctness. Report all three
benchmark metrics; syntax validity alone does not show that generated programs
work.

## Execution limitations

The evaluator rejects imports, attribute access, and unapproved function
calls, and supplies a limited builtins dictionary. These are educational
guardrails, **not a security sandbox**. Do not use it for arbitrary
user-submitted code or untrusted model outputs on a machine containing
sensitive data. A public code-execution service requires a dedicated
OS/container sandbox with strict resource, filesystem, network, and time limits.

## Versioning

Treat v1 tasks as fixed once results are published. Add future tasks under a
new benchmark version rather than silently changing v1. Keep benchmark files
out of training and validation datasets.


## Prompt-strategy diagnostic

The v1 evaluator runs each task in two separate modes against the same
checkpoint and test cases:

- **Name-only:** the original incomplete prefix, for example `def longest_increasing_streak(`. The model must generate the parameters, function header completion, and body.
- **Full-signature:** a supplied function signature ending in `):\n`. The model generates the body after the signature. This isolates some of the signature-completion burden; it is not a pure body-only comparison if the model's training format differs from this prompt format.

For each generated sample, the JSON report records the generated token count
and whether generation stopped on `[EOS]` or reached the configured token
limit. Compare syntax, execution, and functional rates across the two modes.
If full-signature prompting improves results, signature completion is one
contributor to the failure; it does not by itself prove that the model's
underlying reasoning is strong.

The benchmark report contains model-generated code. Review it before running
or sharing it. The evaluator's AST restrictions are guardrails only.

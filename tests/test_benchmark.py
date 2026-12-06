import re
from pathlib import Path
from types import SimpleNamespace

import torch

from core.evaluate_benchmark import (
    build_prompt,
    generate_with_metadata,
    load_tasks,
    parse_generated_source,
    run_function,
    validate_generated_source,
)

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_PATH = ROOT / "benchmarks" / "v1" / "tasks.json"


def test_benchmark_has_unique_task_ids_cases_and_signatures():
    payload, tasks = load_tasks(BENCHMARK_PATH)
    task_ids = [task["task_id"] for task in tasks]
    assert payload["version"] == "1.0"
    assert len(tasks) == 12
    assert len(task_ids) == len(set(task_ids))
    assert all(task["cases"] for task in tasks)
    assert all(task["signature"].endswith("):\n") for task in tasks)


def test_benchmark_function_names_do_not_duplicate_repository_corpus_names():
    _, tasks = load_tasks(BENCHMARK_PATH)
    benchmark_names = {task["function"] for task in tasks}
    corpus_names = set()
    for corpus_file in (ROOT / "data").glob("*.txt"):
        content = corpus_file.read_text(encoding="utf-8")
        corpus_names.update(re.findall(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", content, re.MULTILINE))
    assert benchmark_names.isdisjoint(corpus_names)


def test_prompt_modes_are_distinct_and_correct():
    _, tasks = load_tasks(BENCHMARK_PATH)
    task = tasks[0]
    assert build_prompt(task, "name_only") == task["prompt"]
    assert build_prompt(task, "full_signature") == task["signature"]
    assert build_prompt(task, "full_signature").endswith("):\n")


def test_valid_function_passes_all_checks():
    source = "def add_values(a, b):\n    return a + b\n"
    compiled, error = validate_generated_source(source, "add_values")
    assert error is None
    execution_ok, functional_ok, run_error = run_function(
        compiled, "add_values", [{"args": [4, 7], "expected": 11}]
    )
    assert execution_ok is True
    assert functional_ok is True
    assert run_error is None


def test_syntax_error_is_rejected():
    tree, error = parse_generated_source("def broken(:\n    pass")
    assert tree is None
    assert error.startswith("SyntaxError:")


def test_compile_time_invalid_signature_is_counted_as_syntax_invalid():
    source = "def broken(value, value):\n    return value\n"
    tree, error = parse_generated_source(source)
    compiled, policy_error = validate_generated_source(source, "broken")
    assert tree is None
    assert error.startswith("SyntaxError:")
    assert compiled is None
    assert policy_error.startswith("SyntaxError:")


def test_syntactically_valid_but_disallowed_code_is_not_called_a_syntax_error():
    source = "import os\ndef task():\n    return 1\n"
    tree, error = parse_generated_source(source)
    compiled, policy_error = validate_generated_source(source, "task")
    assert tree is not None
    assert error is None
    assert compiled is None
    assert "exactly one top-level function" in policy_error


def test_attribute_access_and_unapproved_calls_are_rejected():
    attribute_code = "def task(value):\n    return value.__class__\n"
    call_code = "def task(value):\n    return open(value)\n"
    assert validate_generated_source(attribute_code, "task")[0] is None
    assert validate_generated_source(call_code, "task")[0] is None


def test_wrong_answer_is_execution_success_but_not_functional_success():
    source = "def square(value):\n    return value + value\n"
    compiled, error = validate_generated_source(source, "square")
    assert error is None
    execution_ok, functional_ok, run_error = run_function(
        compiled, "square", [{"args": [4], "expected": 16}]
    )
    assert execution_ok is True
    assert functional_ok is False
    assert "expected" in run_error


def test_unknown_function_calls_are_rejected():
    source = "def task(value):\n    return open(value)\n"
    compiled, error = validate_generated_source(source, "task")
    assert compiled is None
    assert "approved built-in" in error


class FakeTokenizer:
    def encode(self, prompt):
        return SimpleNamespace(ids=[1])

    def decode(self, token_ids, skip_special_tokens=True):
        return "def sample():\n    return 1\n"


class FakeModel:
    max_seq_length = 16

    def __init__(self, next_token):
        self.next_token = next_token

    def eval(self):
        return self

    def __call__(self, input_ids):
        logits = torch.zeros((1, input_ids.shape[1], 4))
        logits[:, -1, self.next_token] = 1
        return logits


def test_generation_records_eos_stop_reason():
    _, count, reason = generate_with_metadata(
        FakeModel(3), FakeTokenizer(), "def sample():\n", 3, 5
    )
    assert count == 1
    assert reason == "eos"


def test_generation_records_token_limit_stop_reason():
    _, count, reason = generate_with_metadata(
        FakeModel(2), FakeTokenizer(), "def sample():\n", 3, 4
    )
    assert count == 4
    assert reason == "max_new_tokens"

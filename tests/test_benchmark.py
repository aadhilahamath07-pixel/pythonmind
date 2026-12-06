import json
from pathlib import Path

from core.evaluate_benchmark import (
    load_tasks,
    run_function,
    validate_generated_source,
)


ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_PATH = ROOT / "benchmarks" / "v1" / "tasks.json"


def test_benchmark_has_unique_task_ids_and_cases():
    payload, tasks = load_tasks(BENCHMARK_PATH)
    task_ids = [task["task_id"] for task in tasks]

    assert payload["version"] == "1.0"
    assert len(tasks) >= 10
    assert len(task_ids) == len(set(task_ids))
    assert all(task["cases"] for task in tasks)


def test_valid_function_passes_syntax_execution_and_functional_checks():
    source = "def add_values(a, b):\n    return a + b\n"
    compiled, error = validate_generated_source(source, "add_values")

    assert error is None
    assert compiled is not None

    execution_ok, functional_ok, run_error = run_function(
        compiled,
        "add_values",
        [{"args": [4, 7], "expected": 11}],
    )
    assert execution_ok is True
    assert functional_ok is True
    assert run_error is None


def test_syntax_error_is_rejected():
    compiled, error = validate_generated_source("def broken(:\n    pass", "broken")
    assert compiled is None
    assert error.startswith("SyntaxError:")


def test_imports_and_attribute_access_are_rejected():
    import_code = "import os\ndef task():\n    return 1\n"
    attribute_code = "def task(value):\n    return value.__class__\n"

    assert validate_generated_source(import_code, "task")[0] is None
    assert validate_generated_source(attribute_code, "task")[0] is None


def test_wrong_answer_is_execution_success_but_not_functional_success():
    source = "def square(value):\n    return value + value\n"
    compiled, error = validate_generated_source(source, "square")
    assert error is None

    execution_ok, functional_ok, run_error = run_function(
        compiled,
        "square",
        [{"args": [4], "expected": 16}],
    )
    assert execution_ok is True
    assert functional_ok is False
    assert "expected" in run_error


def test_unknown_function_calls_are_rejected():
    source = "def task(value):\n    return open(value)\n"
    compiled, error = validate_generated_source(source, "task")
    assert compiled is None
    assert "approved built-in" in error

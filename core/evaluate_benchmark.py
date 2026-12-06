"""Evaluate PythonMind generations against the fixed v1 benchmark.

Only a deliberately small Python AST subset is accepted for execution. The
restrictions are educational guardrails, NOT a security sandbox. Never use
this runner for arbitrary code from users or other untrusted sources.
"""

import argparse
import ast
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from core.generate import generate
from core.model import PythonMindModel


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK = ROOT / "benchmarks" / "v1" / "tasks.json"
DEFAULT_TOKENIZER = ROOT / "tokenizer" / "pythonmind_targeted_bpe.json"

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "enumerate": enumerate, "set": set,
    "len": len, "max": max, "min": min, "range": range,
    "round": round, "sorted": sorted, "sum": sum, "zip": zip,
}

ALLOWED_NODES = {
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return,
    ast.Assign, ast.AugAssign, ast.If, ast.For, ast.Expr, ast.Pass,
    ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple,
    ast.Dict, ast.Set, ast.Subscript, ast.Slice, ast.BinOp, ast.UnaryOp,
    ast.BoolOp, ast.Compare, ast.Call, ast.keyword, ast.IfExp,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod,
    ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq,
    ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
}


def load_tasks(path):
    with Path(path).open("r", encoding="utf-8") as file:
        payload = json.load(file)

    tasks = payload.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Benchmark must contain a non-empty 'tasks' list.")

    task_ids = [task.get("task_id") for task in tasks]
    if any(not task_id for task_id in task_ids) or len(task_ids) != len(set(task_ids)):
        raise ValueError("Every task must have a unique, non-empty task_id.")

    for task in tasks:
        required = {"task_id", "category", "prompt", "function", "cases"}
        if not required.issubset(task) or not task["cases"]:
            raise ValueError(f"Invalid benchmark task: {task.get('task_id')}")
        if any("expected" not in case for case in task["cases"]):
            raise ValueError(f"Every case needs an expected value: {task['task_id']}")

    return payload, tasks


def parse_generated_source(source):
    if not isinstance(source, str) or not source.strip() or len(source) > 10000:
        return None, "Generated source is empty or exceeds 10000 characters."
    try:
        tree = ast.parse(source)
        # ast.parse accepts some invalid function signatures (for example,
        # duplicate parameter names); compile catches those before execution.
        compile(tree, "<pythonmind-generated>", "exec")
        return tree, None
    except SyntaxError as error:
        return None, f"SyntaxError: {error.msg} (line {error.lineno})"


def validate_generated_source(source, expected_function):
    """Apply the benchmark execution policy after Python syntax validation."""
    tree, parse_error = parse_generated_source(source)
    if parse_error:
        return None, parse_error

    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return None, "Output must contain exactly one top-level function."

    function_node = tree.body[0]
    if function_node.name != expected_function:
        return None, f"Expected function '{expected_function}', got '{function_node.name}'."
    if function_node.decorator_list or function_node.returns is not None:
        return None, "Decorators and return annotations are not supported."

    args = function_node.args
    if args.posonlyargs or args.vararg or args.kwonlyargs or args.kwarg or args.defaults:
        return None, "Only simple positional function parameters are supported."

    for node in ast.walk(tree):
        if type(node) not in ALLOWED_NODES:
            return None, f"Unsupported syntax: {type(node).__name__}"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return None, "Names beginning with double underscores are not allowed."
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in SAFE_BUILTINS:
                return None, "Only approved built-in function calls are allowed."

    return compile(tree, "<pythonmind-generated>", "exec"), None


def run_function(compiled_code, function_name, cases):
    namespace = {"__builtins__": SAFE_BUILTINS}
    try:
        exec(compiled_code, namespace, namespace)
        function = namespace.get(function_name)
        if not callable(function):
            return False, False, "Expected function was not defined."

        for case_index, case in enumerate(cases, start=1):
            actual = function(*case.get("args", []))
            if actual != case["expected"]:
                return True, False, (
                    f"Case {case_index}: expected {case['expected']!r}, "
                    f"got {actual!r}."
                )
        return True, True, None
    except Exception as error:
        return False, False, f"{type(error).__name__}: {error}"


def load_model(checkpoint_path, tokenizer_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    model = PythonMindModel(
        vocab_size=checkpoint["vocab_size"],
        embedding_dim=checkpoint["embedding_dim"],
        num_heads=checkpoint["num_heads"],
        num_layers=checkpoint["num_layers"],
        max_seq_length=checkpoint["max_seq_length"],
        dropout=0.0,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, tokenizer


def evaluate(model, tokenizer, tasks, max_new_tokens=100):
    eos_id = tokenizer.token_to_id("[EOS]")
    if eos_id is None:
        raise ValueError("Tokenizer does not contain the [EOS] token.")

    results = []
    for task in tasks:
        encoded = tokenizer.encode(task["prompt"])
        input_ids = torch.tensor([encoded.ids], dtype=torch.long)
        output_ids = generate(model, input_ids, eos_id, max_new_tokens=max_new_tokens)
        generated = tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True)

        tree, syntax_error = parse_generated_source(generated)
        syntax_valid = tree is not None
        compiled, policy_error = validate_generated_source(generated, task["function"])

        if compiled is not None:
            execution_success, functional_correct, execution_error = run_function(
                compiled, task["function"], task["cases"]
            )
        else:
            execution_success = False
            functional_correct = False
            execution_error = policy_error

        results.append({
            "task_id": task["task_id"],
            "category": task["category"],
            "syntax_valid": syntax_valid,
            "execution_success": execution_success,
            "functional_correct": functional_correct,
            "error": syntax_error or execution_error,
            "generated_code": generated,
        })

    total = len(results)
    syntax_passes = sum(item["syntax_valid"] for item in results)
    execution_passes = sum(item["execution_success"] for item in results)
    functional_passes = sum(item["functional_correct"] for item in results)
    return {
        "total_tasks": total,
        "syntax_passes": syntax_passes,
        "execution_passes": execution_passes,
        "functional_passes": functional_passes,
        "syntax_rate": syntax_passes / total,
        "execution_rate": execution_passes / total,
        "functional_rate": functional_passes / total,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Run PythonMind Evaluation Benchmark v1.")
    parser.add_argument("--checkpoint", required=True, help="Path to a trained .pt checkpoint.")
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    parser.add_argument("--benchmark", default=str(DEFAULT_BENCHMARK))
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--report", default="benchmark_report.json")
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 512:
        parser.error("--max-new-tokens must be between 1 and 512.")

    payload, tasks = load_tasks(args.benchmark)
    model, tokenizer = load_model(args.checkpoint, args.tokenizer)
    report = evaluate(model, tokenizer, tasks, args.max_new_tokens)
    report.update({
        "benchmark": payload.get("benchmark"),
        "version": payload.get("version"),
        "checkpoint": str(args.checkpoint),
    })

    print(f"\nPythonMind Evaluation Benchmark v{report['version']}")
    print(f"Tasks: {report['total_tasks']}")
    print(f"Syntax validity:        {report['syntax_passes']}/{report['total_tasks']} ({report['syntax_rate']:.1%})")
    print(f"Execution success:      {report['execution_passes']}/{report['total_tasks']} ({report['execution_rate']:.1%})")
    print(f"Functional correctness: {report['functional_passes']}/{report['total_tasks']} ({report['functional_rate']:.1%})")

    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nDetailed report saved to: {report_path.resolve()}")
    print("Note: AST restrictions are guardrails, not a secure sandbox.")


if __name__ == "__main__":
    main()

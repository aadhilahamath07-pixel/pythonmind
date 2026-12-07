import ast
import json
import re

from core.inference import get_model_spec, PythonMindInference


TEST_DATA_PATH = "data/python_unseen_tests_signatures.json"


def extract_python(generated_text: str) -> str:
    fenced = re.findall(r"```(?:python)?\s*(.*?)```", generated_text, re.DOTALL)
    if fenced:
        candidate = fenced[0].strip()
    else:
        candidate = generated_text

    try:
        tree = ast.parse(candidate)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                segment = ast.get_source_segment(candidate, node)
                if segment:
                    return segment
    except SyntaxError:
        pass

    lines = candidate.splitlines()
    function_start = next(
        (
            index
            for index, line in enumerate(lines)
            if line.startswith("def ") or line.startswith("async def ")
        ),
        None,
    )
    if function_start is None:
        return candidate

    extracted = [lines[function_start]]
    for line in lines[function_start + 1 :]:
        if line and not line.startswith((" ", "\t")):
            break
        extracted.append(line)
    return "\n".join(extracted).rstrip()


def evaluate_pro() -> tuple[int, int, int]:
    engine = PythonMindInference(get_model_spec("pro"))

    with open(TEST_DATA_PATH, "r", encoding="utf-8") as file:
        tests = json.load(file)

    syntax_passes = 0
    functional_passes = 0

    print("\n========== PYTHONMIND PRO UNSEEN EVALUATION ==========")

    for test in tests:
        prompt = (
            f"Write a Python function named `{test['function']}` for this task:\n"
            f"{test['prompt']}\n"
            "Use the function signature implied by the task and include no prose."
        )
        generated = engine.generate(
            prompt,
            max_new_tokens=256,
            temperature=0.1,
            top_k=50,
            top_p=0.95,
            seed=42,
        )
        code = extract_python(generated)

        print("\n" + "=" * 50)
        print("TEST:", test["name"])
        print("Generated Code:\n", code)

        try:
            ast.parse(code)
            compiled_code = compile(code, "<generated>", "exec")
        except SyntaxError as error:
            print("Syntax Error:", error)
            print("Syntax: FAILED")
            print("Functional Test: SKIPPED")
            continue

        syntax_passes += 1
        print("Syntax: PASSED")

        try:
            namespace = {}
            safe_builtins = {
                "abs": abs,
                "any": any,
                "bool": bool,
                "float": float,
                "int": int,
                "len": len,
                "max": max,
                "min": min,
                "range": range,
                "sum": sum,
                "str": str,
            }
            exec(
                compiled_code,
                {"__builtins__": safe_builtins},
                namespace,
            )
            function = namespace.get(test["function"])
            if not callable(function):
                raise ValueError("Expected function was not generated")

            actual = function(*test["args"])
            if actual == test["expected"]:
                functional_passes += 1
                print("Functional Test: PASSED")
            else:
                print("Functional Test: FAILED")
                print("Expected:", test["expected"])
                print("Actual:", actual)
        except Exception as error:
            print("Execution Error:", error)
            print("Functional Test: FAILED")

    total = len(tests)
    print("\n========== PYTHONMIND PRO SUMMARY ==========")
    print("Model: Qwen/Qwen2.5-Coder-0.5B-Instruct")
    print("Total Tests:", total)
    print(f"Syntax Passes: {syntax_passes}/{total}")
    print(f"Functional Passes: {functional_passes}/{total}")
    print(f"Syntax Success Rate: {syntax_passes / total * 100:.2f}%")
    print(f"Functional Success Rate: {functional_passes / total * 100:.2f}%")
    print("============================================")

    return total, syntax_passes, functional_passes


if __name__ == "__main__":
    evaluate_pro()

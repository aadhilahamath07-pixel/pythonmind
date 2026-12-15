"""Audit the targeted train/validation corpora before another training run."""
import argparse
import ast
import json
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TOKENIZER = ROOT / "tokenizer" / "pythonmind_targeted_bpe.json"
DATASETS = {
    "train": ROOT / "data" / "python_train_targeted_split.txt",
    "validation": ROOT / "data" / "python_validation_targeted.txt",
}
FEATURE_NODES = (
    ast.If, ast.For, ast.While, ast.Try, ast.ListComp, ast.SetComp,
    ast.DictComp, ast.GeneratorExp, ast.Lambda, ast.Call, ast.Return,
)


def audit_dataset(path, tokenizer, max_seq_length):
    source = Path(path).read_text(encoding="utf-8")
    tree = ast.parse(source)
    functions = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    records = []
    structures = Counter()
    ast_signatures = {}

    for node in functions:
        code = ast.get_source_segment(source, node)
        token_count = len(tokenizer.encode(code).ids)
        signature = ast.dump(node, include_attributes=False)
        ast_signatures.setdefault(signature, []).append(node.name)
        for child in ast.walk(node):
            for node_type in FEATURE_NODES:
                if isinstance(child, node_type):
                    structures[node_type.__name__] += 1
        records.append({
            "name": node.name,
            "token_count": token_count,
            "line_count": node.end_lineno - node.lineno + 1,
            "has_return": any(isinstance(child, ast.Return) for child in ast.walk(node)),
            "exceeds_context": token_count > max_seq_length,
        })

    duplicates = [
        names for names in ast_signatures.values() if len(names) > 1
    ]
    return {
        "path": str(path),
        "function_count": len(records),
        "unique_function_names": len({item["name"] for item in records}),
        "duplicate_function_names": sorted(
            name for name, count in Counter(item["name"] for item in records).items()
            if count > 1
        ),
        "duplicate_ast_groups": duplicates,
        "token_count": {
            "minimum": min((item["token_count"] for item in records), default=0),
            "maximum": max((item["token_count"] for item in records), default=0),
            "average": (
                sum(item["token_count"] for item in records) / len(records)
                if records else 0
            ),
            "over_context": sum(item["exceeds_context"] for item in records),
        },
        "functions_without_return": [
            item["name"] for item in records if not item["has_return"]
        ],
        "structure_counts": dict(sorted(structures.items())),
        "functions": records,
    }


def audit_corpora(train_path, validation_path, tokenizer, max_seq_length=128):
    train = audit_dataset(train_path, tokenizer, max_seq_length)
    validation = audit_dataset(validation_path, tokenizer, max_seq_length)
    train_names = {item["name"] for item in train["functions"]}
    validation_names = {item["name"] for item in validation["functions"]}
    train_sources = {
        ast.dump(node, include_attributes=False)
        for path in (train_path,)
        for source in [Path(path).read_text(encoding="utf-8")]
        for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    validation_sources = {
        ast.dump(node, include_attributes=False)
        for path in (validation_path,)
        for source in [Path(path).read_text(encoding="utf-8")]
        for node in ast.parse(source).body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    return {
        "train": train,
        "validation": validation,
        "cross_split_name_overlap": sorted(train_names & validation_names),
        "cross_split_identical_ast_count": len(train_sources & validation_sources),
        "max_seq_length": max_seq_length,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER))
    parser.add_argument("--train", default=str(DATASETS["train"]))
    parser.add_argument("--validation", default=str(DATASETS["validation"]))
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--report", default="reports/targeted_corpus_audit_v1.json")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_file(args.tokenizer)
    report = audit_corpora(
        args.train, args.validation, tokenizer, args.max_seq_length
    )
    output = Path(args.report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for split in ("train", "validation"):
        item = report[split]
        print(
            f"{split}: {item['function_count']} functions; "
            f"tokens min/avg/max="
            f"{item['token_count']['minimum']}/"
            f"{item['token_count']['average']:.1f}/"
            f"{item['token_count']['maximum']}; "
            f"over context={item['token_count']['over_context']}; "
            f"duplicate AST groups={len(item['duplicate_ast_groups'])}"
        )
    print(
        "Cross-split overlap: "
        f"{len(report['cross_split_name_overlap'])} names, "
        f"{report['cross_split_identical_ast_count']} identical ASTs"
    )
    print(f"Detailed audit saved to: {output.resolve()}")


if __name__ == "__main__":
    main()

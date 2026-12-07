import argparse

from core.inference import get_model_spec, list_model_specs, PythonMindInference


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate Python code with a PythonMind experimental SLM."
    )
    parser.add_argument("prompt", nargs="+", help="Python code prompt")
    parser.add_argument(
        "--model",
        default="pro",
        choices=[spec.name for spec in list_model_specs()],
    )
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    inference = PythonMindInference(get_model_spec(args.model), args.device)
    prompt = " ".join(args.prompt)
    print(
        inference.generate(
            prompt=prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            seed=args.seed,
        )
    )


if __name__ == "__main__":
    main()

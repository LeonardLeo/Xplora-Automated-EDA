import argparse
from pathlib import Path
from .core import analyse


def main():
    parser = argparse.ArgumentParser(description="Create a local Xplora EDA report")
    parser.add_argument("data", type=Path)
    parser.add_argument("--target")
    parser.add_argument("--task", choices=["classification", "regression", "forecasting", "exploration"])
    parser.add_argument("--max-relationship-rows", type=int, default=50_000)
    parser.add_argument("--separator", default=",")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--include-values", action="store_true")
    args = parser.parse_args()
    report = analyse(args.data, target=args.target, separator=args.separator,
                     include_values=args.include_values, task=args.task,
                     max_relationship_rows=args.max_relationship_rows)
    args.output.mkdir(parents=True, exist_ok=True)
    report.to_json(args.output / "profile.json")
    report.to_html(args.output / "profile.html")
    print(f"Reports written to {args.output}")


if __name__ == "__main__":
    main()

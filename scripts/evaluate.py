import argparse
from pathlib import Path

from models.evaluation import evaluate
from models.training import manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path("artifacts/metrics") / args.model.name
    print(evaluate(manifest(args.manifest), args.root, args.model, output))

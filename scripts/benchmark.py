"""Execute the comparison and ablation matrix on a fixed manifest."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


EXPERIMENTS = [
    ("svm", "svm", []), ("knn", "knn", []), ("forest", "forest", []),
    ("rgb_bilstm", "cnn_bilstm", []),
    ("gray_bilstm", "cnn_bilstm", ["--rgb-variant", "filtered"]),
    ("masked_bilstm", "cnn_bilstm", ["--rgb-variant", "segmented"]),
    ("rgb_cnn", "cnn", []),
    ("motion_gru", "motion_gru", []),
    ("motion_gru_no_flow", "motion_gru", ["--no-flow"]),
]


def run(args):
    output = args.output if args.smoke else Path("artifacts")
    experiment_records = []
    for name, model, flags in EXPERIMENTS:
        version = f"{args.prefix}-{name}"
        models, metrics = output / "models", output / "metrics" / version
        train = [sys.executable, "-m", "scripts.train", str(args.manifest), model, version,
                 "--root", str(args.root), "--output", str(models), *flags]
        if args.smoke:
            train.append("--smoke")
        if args.config:
            train.extend(["--config", str(args.config)])
        if args.epochs is not None:
            train.extend(["--epochs", str(args.epochs)])
        if args.batch_size is not None:
            train.extend(["--batch-size", str(args.batch_size)])
        subprocess.run(train, check=True)
        subprocess.run([sys.executable, "-m", "scripts.evaluate", str(args.manifest), str(models / version),
                        "--root", str(args.root), "--output", str(metrics)], check=True)
        result = json.loads((metrics / "metrics.json").read_text(encoding="utf-8"))
        experiment_records.append({k: v for k, v in result.items() if not isinstance(v, (dict, list))})
    destination = output / "plots" / args.prefix
    destination.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(experiment_records)
    comparison.to_csv(destination / "comparison.csv", index=False)
    comparison.to_json(destination / "comparison.json", orient="records", indent=2)
    ax = comparison.set_index("version")[["balanced_accuracy", "f1_macro"]].plot.bar(figsize=(11, 5))
    ax.set(ylim=(0, 1), ylabel="Score sur le jeu de test")
    ax.figure.tight_layout()
    ax.figure.savefig(destination / "comparison.png")
    plt.close(ax.figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("prefix", help="Identifiant inédit pour les versions de ce lot.")
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("data/processed/smoke_benchmark"),
                        help="Dossier de sortie pour un lot marqué --smoke.")
    run(parser.parse_args())

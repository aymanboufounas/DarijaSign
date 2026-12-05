import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def analyze(table):
    counts = lambda column: {str(k): int(v) for k, v in table[column].value_counts().items()}
    return {"videos": len(table), "classes": counts("sign_id"),
            "signers": counts("signer_id"), "splits": counts("split"),
            "duration": table.duration.describe().fillna(0).to_dict()}


def export(table, destination):
    destination.mkdir(parents=True, exist_ok=True)
    stats = analyze(table)
    (destination / "dataset.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    for key, title in (("classes", "Classes"), ("signers", "Signataires")):
        values = pd.Series(stats[key], dtype=int)
        values.to_csv(destination / f"{key}.csv", header=["videos"])
        if len(values):
            ax = values.rename(index={"": "Identifiant absent"}).plot.bar(figsize=(max(7, len(values) * .28), 4))
            ax.set(ylabel="Vidéos", title=title)
            ax.figure.tight_layout()
            ax.figure.savefig(destination / f"{key}.png")
            plt.close(ax.figure)
    fig, ax = plt.subplots()
    ax.hist(table.duration, bins=15)
    ax.set(xlabel="Durée (s)", ylabel="Vidéos")
    fig.savefig(destination / "durations.png")
    plt.close(fig)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/plots/dataset"))
    args = parser.parse_args()
    print(json.dumps(export(pd.read_csv(args.manifest, keep_default_na=False), args.output), ensure_ascii=False))

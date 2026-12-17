"""Read source metadata only; do not assume permission to use or redistribute data."""

import argparse
import json
from urllib.request import Request, urlopen

import pandas as pd

SOURCES = {
    f"{key}-v{v}": f"https://data.mendeley.com/public-api/datasets/{key}/snapshot/{v}"
    for key, v in [("85hhbtykrp", 1), ("85hhbtykrp", 2), ("23phgyt3mt", 1)]
}
SOURCES["DODa-10K"] = "https://huggingface.co/api/datasets/MBZUAI-Paris/DODa-10K"


def audit(path):
    if str(path).endswith(".jsonl"):
        df = pd.read_json(path, lines=True, dtype=False)
        if "generation_mode" not in df:
            raise ValueError("Provenance manquante")
        groups = df.groupby("generation_mode", dropna=False)
    else:
        df = pd.read_csv(path, keep_default_na=False, dtype=str)
        groups = [("sentences.csv", df)]
    for name, group in groups:
        data = group.fillna("").astype(str).apply(lambda col: col.str.strip())
        print(
            json.dumps(
                {
                    "group": str(name),
                    "rows": len(group),
                    "missing": data.eq("").sum().to_dict(),
                    "duplicates": int(data.duplicated().sum()),
                    "distinct": data.nunique().to_dict(),
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--doda", help="sentences.csv or darija_parallel.jsonl")
    args = parser.parse_args()
    if args.doda:
        audit(args.doda)
    else:
        errors = 0
        for name, url in SOURCES.items():
            try:
                with urlopen(
                    Request(url, headers={"Accept": "application/json"}), timeout=20
                ) as response:
                    info = json.load(response)
                print(
                    name,
                    json.dumps(
                        {
                            k: info[k]
                            for k in [
                                "name",
                                "doi",
                                "version",
                                "license",
                                "contributors",
                                "cardData",
                                "siblings",
                                "files",
                                "sha",
                            ]
                            if k in info
                        },
                        ensure_ascii=False,
                    ),
                )
            except (OSError, ValueError) as exc:
                print(name, str(exc))
                errors += 1
        raise SystemExit(bool(errors))

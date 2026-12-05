import argparse
from pathlib import Path
import re

from models.training import KINDS, manifest, train
from settings import load_config


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("kind", choices=KINDS)
    parser.add_argument("version")
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--config", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--rgb-variant", choices=["raw", "filtered", "segmented"], default="raw")
    parser.add_argument("--no-flow", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Exclut le modèle de la reconnaissance sur le site.")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}", args.version):
        parser.error("Version de modèle invalide.")
    config = load_config(args.config)
    config.update(rgb_variant=args.rgb_variant, use_flow=not args.no_flow)
    for key, value in (("max_epochs", args.epochs), ("batch_size", args.batch_size)):
        if value is not None:
            if value < 1:
                parser.error(f"{key} doit être positif.")
            config[key] = value
    print(train(manifest(args.manifest), args.root, args.output, args.version, args.kind, config,
                smoke=args.smoke)["validation"])

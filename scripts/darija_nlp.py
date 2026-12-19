"""Prepare, train, and evaluate the local English-to-Darija Keras model."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="Download DODa and build leak-free train/val/test splits")
    train = sub.add_parser("train", help="Train the Keras Transformer on the local GPU")
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--batch", type=int, default=32)
    test = sub.add_parser("evaluate", help="Evaluate a trained model on held-out sentences")
    test.add_argument("--limit", type=int, default=200, help="Test examples (0 = all)")
    translate = sub.add_parser("translate", help="Try the trained model")
    translate.add_argument("text", nargs="+")
    args = parser.parse_args()
    if args.command == "prepare":
        from ai.nlp.darija import corpus, sources
        print("DODa: CC BY-NC 4.0, attribution required; non-commercial use only.", flush=True)
        sources.fetch_doda(lexicon=False)
        _, report = corpus.build(lexicon=False, doda10k=False)
        print(json.dumps(report["splits"], ensure_ascii=False, indent=2))
        print("Corpus report:", corpus.OUT / "report.md")
    elif args.command == "train":
        if args.epochs < 1 or args.batch < 1:
            parser.error("--epochs and --batch must be positive")
        from ai.nlp.darija import scratch
        print("Completed:", scratch.train(epochs=args.epochs, batch=args.batch))
    elif args.command == "evaluate":
        if args.limit < 0:
            parser.error("--limit must be non-negative")
        from ai.nlp.darija import evaluate
        print("Report:", evaluate.run(limit=args.limit or None))
    else:
        from ai.nlp.darija.service import translate_english
        result = translate_english(" ".join(args.text), allow_demo=False)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result["status"] != "ok":
            raise SystemExit("Train the Darija model first: darija.cmd train")


if __name__ == "__main__":
    main()

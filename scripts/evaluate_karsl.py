"""Evaluate the latest completed KArSL model on its held-out signer."""

from ai.evaluation.report import evaluate
from ai.recognition.inference import models
from scripts.karsl_demo import SOURCE


def main():
    model = next((item for item in models() if
                  item.get("kind") == "cnn_lstm_transfer"
                  and SOURCE in item.get("dataset_sources", [])), None)
    if model is None:
        raise ValueError("Aucun modèle KArSL terminé. Lancez pipeline.cmd train-karsl --reviewed après vérification.")
    print("Évaluation KArSL du modèle", model["run"], "sur le signataire de test", flush=True)
    metrics = evaluate(model["run"])
    rejected = sum(row[-1] for row in metrics["matrix"])
    print("Vidéos :", metrics["samples"], "· exactitude :", f'{100 * metrics["accuracy"]:.1f}%',
          "· refusées :", rejected, "· signataires de test :", metrics["signers"], flush=True)
    print("Rapport : artifacts/models/studio/" + model["run"] + "/metrics.json", flush=True)
    print("Résultat limité à 5 signes KArSL et à un seul signataire de test.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"Évaluation interrompue · {exc}") from exc

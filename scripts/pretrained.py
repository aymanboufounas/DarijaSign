"""Download and verify the official MobileNetV2 backbone for offline training."""

from settings import ROOT
from scripts.download_data import download
from scripts.prepare_dataset import digest

FILENAME = "mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_96_no_top.h5"
URL = "https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/" + FILENAME
SHA256 = "8b474d1d1d281884fdbae8a4ff671a6c8edbbb62605cfbf6c7e827424bf91739"
WEIGHTS = ROOT / "data/pretrained/models" / FILENAME


def verify(path=WEIGHTS):
    if not path.is_file():
        raise ValueError("Poids MobileNetV2 absents. Lancez pipeline.cmd weights.")
    checksum = digest(path)
    if checksum != SHA256:
        raise ValueError(f"Empreinte MobileNetV2 incorrecte : {path}")
    return checksum


def acquire(path=WEIGHTS):
    if not path.exists():
        print("Téléchargement du backbone MobileNetV2 officiel (environ 9 Mo)", flush=True)
        download(URL, path, SHA256)
    verify(path)
    print("MobileNetV2 vérifié :", path, flush=True)


if __name__ == "__main__":
    try:
        acquire()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Poids indisponibles : {exc}") from exc

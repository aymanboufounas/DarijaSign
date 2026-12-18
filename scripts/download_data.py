"""Read public Mendeley metadata and download only explicitly selected file URLs."""
import argparse
import errno
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener, urlopen

DATASETS = ("23phgyt3mt", "85hhbtykrp")


def metadata(dataset):
    request = Request(f"https://data.mendeley.com/public-api/datasets/{dataset}/snapshot/1",
                      headers={"Accept": "application/json"})
    with urlopen(request, timeout=30) as response:
        return json.load(response)


class HTTPSRedirects(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        if urlsplit(newurl).scheme != "https":
            raise ValueError("Redirection non HTTPS.")
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def download(url, destination, sha256=None, *, progress=False):
    if urlsplit(url).scheme != "https":
        raise ValueError("URL HTTPS requise.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    temporary = None
    try:
        opener = build_opener(HTTPSRedirects())
        with opener.open(url, timeout=60) as response, NamedTemporaryFile(
                dir=destination.parent, suffix=".part", delete=False) as file:
            temporary = Path(file.name)
            received = 0
            next_report = 100 * 1024 * 1024
            while block := response.read(1024 * 1024):
                digest.update(block)
                file.write(block)
                received += len(block)
                if progress and received >= next_report:
                    print(f"Téléchargé : {received // (1024 * 1024)} Mo", flush=True)
                    next_report += 100 * 1024 * 1024
        if sha256 and digest.hexdigest() != sha256.lower():
            raise ValueError("SHA-256 ne correspond pas.")
        # Exclusive destination creation avoids replacing local data.
        try:
            destination.hardlink_to(temporary)
        except OSError as exc:
            if exc.errno not in {errno.EPERM, errno.ENOTSUP, errno.EXDEV, errno.ENOSYS}:
                raise
            # Docker Desktop shared folders may lack hard links. Keep exclusive creation.
            with temporary.open("rb") as source, destination.open("xb") as target:
                try:
                    shutil.copyfileobj(source, target, 1024 * 1024)
                    target.flush()
                except OSError:
                    target.close()
                    destination.unlink(missing_ok=True)
                    raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--url", help="URL HTTPS de téléchargement publiée pour le fichier choisi.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    try:
        if args.url:
            if args.output is None:
                parser.error("--output est requis avec --url.")
            download(args.url, args.output, args.sha256)
        else:
            print(json.dumps(metadata(args.dataset), indent=2, ensure_ascii=False))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\nImport manuel : https://data.mendeley.com/datasets/{args.dataset}/1\n")

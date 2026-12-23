"""Scarica il dataset S2 in data/raw e ne verifica l'integrita'.

Uso (dalla radice del repository):
    python -m src.download_data
"""
import hashlib
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

# nome file -> (id Google Drive, sha256)
FILES = {
    "data.parquet": (
        "1HEDwRhztT-z4rtsleen8iivH3Q7f7WxH",
        "5d81f06228ad0b4dadec003eeaaeb47404b509b72d206f17be2b844b67924062",
    ),
    "target.parquet": (
        "1aP9J1O-QCQV8r5a1mkvVkwfOIvJNDnqx",
        "600bb2e0ff7f91c95144c98df6b9bd3b1de77b2265d79f6989ae4c3bbd5cb595",
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, (file_id, expected) in FILES.items():
        path = RAW_DIR / name
        if path.exists() and sha256(path) == expected:
            print(f"{name}: gia' presente")
            continue

        import gdown  # serve solo se il file manca

        gdown.download(id=file_id, output=str(path), quiet=False)
        if not path.exists() or sha256(path) != expected:
            raise RuntimeError(f"{name}: download fallito o file diverso da quello atteso")
        print(f"{name}: ok")


if __name__ == "__main__":
    main()

"""Download and verify the UNSW-NB15 benchmark training and testing splits."""

from pathlib import Path
import sys
import requests

FILES = {
    "UNSW_NB15_training-set.csv": "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/main/UNSW_NB15_training-set.csv",
    "UNSW_NB15_testing-set.csv": "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_testing-set.csv",
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def download_file(url: str, destination: Path, chunk_size: int = 1024 * 256) -> None:
    """Stream a remote file to disk atomically via a temporary part file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"[skip] {destination.name} already exists ({destination.stat().st_size:,} bytes)")
        return

    tmp_path = destination.with_suffix(destination.suffix + ".part")
    print(f"[download] {url} -> {destination}")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with tmp_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    handle.write(chunk)

    if tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded empty file from {url}")

    tmp_path.replace(destination)
    print(f"[ok] {destination.name} ({destination.stat().st_size:,} bytes)")


def main() -> int:
    for filename, url in FILES.items():
        download_file(url, RAW_DIR / filename)
    return 0


if __name__ == "__main__":
    sys.exit(main())

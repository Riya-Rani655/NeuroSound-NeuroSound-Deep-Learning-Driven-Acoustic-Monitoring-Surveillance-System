from pathlib import Path
import urllib.request


PANN_DATA_DIR = Path.home() / "panns_data"
PANN_CHECKPOINT_PATH = PANN_DATA_DIR / "Cnn14_mAP=0.431.pth"
AUDIOSET_LABELS_PATH = PANN_DATA_DIR / "class_labels_indices.csv"
CHECKPOINT_URL = (
    "https://zenodo.org/record/3987831/files/"
    "Cnn14_mAP%3D0.431.pth?download=1"
)
AUDIOSET_LABELS_URL = (
    "https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/"
    "class_labels_indices.csv"
)


def download_file(url, destination, minimum_size=1):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(destination.name + ".download")
    try:
        print(f"Downloading {destination.name} to {destination}")
        with urllib.request.urlopen(url, timeout=60) as response:
            with temporary_path.open("wb") as output:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
        if temporary_path.stat().st_size < minimum_size:
            raise RuntimeError(
                f"Downloaded file is smaller than expected: {temporary_path}"
            )
        temporary_path.replace(destination)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise


def ensure_panns_assets():
    if not AUDIOSET_LABELS_PATH.is_file():
        download_file(AUDIOSET_LABELS_URL, AUDIOSET_LABELS_PATH)
    if (
        not PANN_CHECKPOINT_PATH.is_file()
        or PANN_CHECKPOINT_PATH.stat().st_size < 300_000_000
    ):
        download_file(CHECKPOINT_URL, PANN_CHECKPOINT_PATH, minimum_size=300_000_000)

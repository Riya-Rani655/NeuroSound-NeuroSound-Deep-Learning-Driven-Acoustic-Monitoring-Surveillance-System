import io
import sys
from pathlib import Path

import gradio as gr
import joblib
import librosa
import numpy as np
import torch


SPACE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SPACE_DIR
CLASSIFIER_PATH = PROJECT_DIR / "models" / "panns_esc50_classifier.joblib"
PANN_DATA_DIR = Path.home() / "panns_data"
PANN_CHECKPOINT_PATH = PANN_DATA_DIR / "Cnn14_mAP=0.431.pth"
AUDIOSET_LABELS_PATH = PANN_DATA_DIR / "class_labels_indices.csv"
SAMPLE_RATE = 32_000

sys.path.insert(0, str(PROJECT_DIR))


def ensure_panns_assets():
    import urllib.request

    PANN_DATA_DIR.mkdir(parents=True, exist_ok=True)
    labels_url = (
        "https://storage.googleapis.com/us_audioset/youtube_corpus/v1/csv/"
        "class_labels_indices.csv"
    )
    checkpoint_url = (
        "https://zenodo.org/record/3987831/files/"
        "Cnn14_mAP%3D0.431.pth?download=1"
    )
    if not AUDIOSET_LABELS_PATH.is_file():
        urllib.request.urlretrieve(labels_url, AUDIOSET_LABELS_PATH)
    if not PANN_CHECKPOINT_PATH.is_file():
        urllib.request.urlretrieve(checkpoint_url, PANN_CHECKPOINT_PATH)


ensure_panns_assets()
from panns_inference import AudioTagging

classifier_bundle = joblib.load(CLASSIFIER_PATH)
torch_load = torch.load


def patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return torch_load(*args, **kwargs)


torch.load = patched_torch_load
audio_tagger = AudioTagging(
    checkpoint_path=str(PANN_CHECKPOINT_PATH),
    device="cuda" if torch.cuda.is_available() else "cpu",
)
classifiers = classifier_bundle["classifiers"]
class_names = classifier_bundle["class_names"]


def classify(audio):
    if audio is None:
        return "Upload or record a WAV file.", None

    waveform, _ = librosa.load(audio, sr=SAMPLE_RATE, mono=True)
    if waveform.size == 0:
        return "The uploaded audio contains no samples.", None

    sample_count = SAMPLE_RATE * 5
    if waveform.size < sample_count:
        waveform = np.pad(waveform, (0, sample_count - waveform.size))
    else:
        waveform = waveform[:sample_count]

    _, embedding = audio_tagger.inference(
        np.expand_dims(waveform.astype(np.float32, copy=False), axis=0)
    )
    probabilities = np.mean(
        [classifier.predict_proba(embedding)[0] for classifier in classifiers],
        axis=0,
    )
    top_indices = np.argsort(probabilities)[::-1][:5]
    results = {
        class_names[int(index)]: float(probabilities[int(index)]) * 100
        for index in top_indices
    }
    top_label = class_names[int(top_indices[0])]
    top_score = results[top_label]
    summary = (
        f"Primary candidate: {top_label.replace('_', ' ')} "
        f"({top_score:.1f}% probability)"
    )
    return summary, results


demo = gr.Interface(
    fn=classify,
    inputs=gr.Audio(
        sources=["upload", "microphone"],
        type="filepath",
        label="Environmental audio",
    ),
    outputs=[
        gr.Textbox(label="Primary prediction"),
        gr.Label(num_top_classes=5, label="ESC-50 probabilities"),
    ],
    title="NeuroSound",
    description=(
        "PANNs CNN14 + five-model ESC-50 SVM ensemble. "
        "Scores are model estimates, not confirmed detections."
    ),
)

if __name__ == "__main__":
    demo.launch()

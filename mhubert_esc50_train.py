import argparse
import json
import os
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from transformers import AutoModel, Wav2Vec2FeatureExtractor


MODEL_ID = "utter-project/mHuBERT-147"
FEATURE_POOLING = "temporal mean and standard deviation"
FEATURE_VERSION = 2
SAMPLE_RATE = 16_000
DURATION_SECONDS = 5
NUM_SAMPLES = SAMPLE_RATE * DURATION_SECONDS
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "mhubert_results"
FEATURES_PATH = OUTPUT_DIR / "esc50_mhubert_features.npy"
FEATURES_METADATA_PATH = OUTPUT_DIR / "esc50_mhubert_features.json"
METRICS_PATH = OUTPUT_DIR / "esc50_mhubert_metrics.json"
CLASSIFIER_PATH = PROJECT_DIR / "models" / "mhubert_esc50_classifier.joblib"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract frozen mHuBERT features and evaluate an ESC-50 classifier."
    )
    parser.add_argument(
        "--dataset-dir",
        default=os.environ.get("ESC50_DIR"),
        help="ESC-50 root directory containing meta/esc50.csv and audio/.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Audio clips per mHuBERT inference batch. Reduce this if memory is limited.",
    )
    parser.add_argument(
        "--recompute-features",
        action="store_true",
        help="Ignore the cached features and extract them again.",
    )
    args = parser.parse_args()
    if not args.dataset_dir:
        parser.error(
            "Set ESC50_DIR or pass --dataset-dir pointing to the ESC-50 root folder."
        )
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")
    return args


def load_esc50(dataset_dir):
    root = Path(dataset_dir).expanduser().resolve()
    metadata_path = root / "meta" / "esc50.csv"
    audio_dir = root / "audio"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"ESC-50 metadata CSV not found: {metadata_path}")
    if not audio_dir.is_dir():
        raise FileNotFoundError(f"ESC-50 audio directory not found: {audio_dir}")

    metadata = pd.read_csv(metadata_path)
    required_columns = {"filename", "category"}
    missing_columns = required_columns.difference(metadata.columns)
    if missing_columns:
        raise ValueError(
            f"ESC-50 metadata is missing required columns: {sorted(missing_columns)}"
        )

    filenames = metadata["filename"].astype(str).tolist()
    if "fold" not in metadata.columns:
        filename_folds = metadata["filename"].astype(str).str.extract(
            r"^([1-5])-", expand=False
        )
        if filename_folds.isna().any():
            invalid_filename = metadata.loc[filename_folds.isna(), "filename"].iloc[0]
            raise ValueError(
                "ESC-50 metadata has no 'fold' column, and fold could not be "
                "recovered from the standard filename prefix. "
                f"Unexpected filename: {invalid_filename!r}"
            )
        metadata["fold"] = filename_folds.astype(int)
        print("Metadata has no 'fold' column; recovered folds from audio filenames.")

    audio_paths = [audio_dir / filename for filename in filenames]
    missing_audio = [str(path) for path in audio_paths if not path.is_file()]
    if missing_audio:
        raise FileNotFoundError(
            f"{len(missing_audio)} audio files are missing; first missing file: "
            f"{missing_audio[0]}"
        )
    return metadata, audio_paths


def load_waveform(path):
    waveform, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    if waveform.shape[0] < NUM_SAMPLES:
        waveform = np.pad(waveform, (0, NUM_SAMPLES - waveform.shape[0]))
    else:
        waveform = waveform[:NUM_SAMPLES]
    return waveform.astype(np.float32, copy=False)


def cache_is_valid(filenames):
    if not FEATURES_PATH.is_file() or not FEATURES_METADATA_PATH.is_file():
        return False
    with FEATURES_METADATA_PATH.open("r", encoding="utf-8") as file:
        cache_metadata = json.load(file)
    return (
        cache_metadata.get("model_id") == MODEL_ID
        and cache_metadata.get("sample_rate") == SAMPLE_RATE
        and cache_metadata.get("feature_version") == FEATURE_VERSION
        and cache_metadata.get("feature_pooling") == FEATURE_POOLING
        and cache_metadata.get("filenames") == filenames
    )


def extract_features(audio_paths, filenames, batch_size, device, recompute_features):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not recompute_features and cache_is_valid(filenames):
        print(f"Loading cached mHuBERT features from {FEATURES_PATH}")
        return np.load(FEATURES_PATH)

    print(f"Loading pretrained checkpoint {MODEL_ID} on {device}")
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID)
    model = AutoModel.from_pretrained(MODEL_ID).to(device)
    model.eval()

    embeddings = []
    for start in range(0, len(audio_paths), batch_size):
        batch_paths = audio_paths[start : start + batch_size]
        waveforms = [load_waveform(path) for path in batch_paths]
        inputs = feature_extractor(
            waveforms,
            sampling_rate=SAMPLE_RATE,
            padding=True,
            return_tensors="pt",
        )
        input_values = inputs["input_values"].to(device)

        with torch.inference_mode():
            hidden_states = model(input_values=input_values).last_hidden_state
            mean_embeddings = hidden_states.mean(dim=1)
            std_embeddings = hidden_states.std(dim=1, unbiased=False)
            batch_embeddings = torch.cat(
                (mean_embeddings, std_embeddings), dim=1
            ).cpu().numpy()
        embeddings.append(batch_embeddings.astype(np.float32, copy=False))

        completed = min(start + len(batch_paths), len(audio_paths))
        print(f"Extracted features for {completed}/{len(audio_paths)} clips")

    features = np.concatenate(embeddings, axis=0)
    np.save(FEATURES_PATH, features)
    with FEATURES_METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "model_id": MODEL_ID,
                "sample_rate": SAMPLE_RATE,
                "feature_version": FEATURE_VERSION,
                "feature_pooling": FEATURE_POOLING,
                "filenames": filenames,
            },
            file,
            indent=2,
        )
    return features


def classifier_candidates():
    candidates = []
    for c_value in (0.1, 1.0, 10.0):
        candidates.append(
            (
                f"logistic_regression_c={c_value:g}",
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        C=c_value,
                        max_iter=2000,
                        solver="lbfgs",
                        random_state=42,
                    ),
                ),
            )
        )

    for c_value in (1.0, 10.0, 100.0):
        candidates.append(
            (
                f"rbf_svm_c={c_value:g}",
                make_pipeline(
                    StandardScaler(),
                    SVC(C=c_value, kernel="rbf", gamma="scale"),
                ),
            )
        )
    return candidates


def choose_classifier(features, labels, folds, candidate_name):
    """Choose hyperparameters using only the supplied training folds."""
    fold_values = sorted(np.unique(folds))
    if len(fold_values) < 2:
        raise ValueError("At least two training folds are required for tuning.")

    scores = []
    for name, classifier in classifier_candidates():
        validation_scores = []
        for validation_fold in fold_values:
            inner_train = folds != validation_fold
            inner_validation = folds == validation_fold
            classifier.fit(features[inner_train], labels[inner_train])
            predictions = classifier.predict(features[inner_validation])
            validation_scores.append(
                accuracy_score(labels[inner_validation], predictions)
            )
        scores.append((float(np.mean(validation_scores)), name))

    best_score, best_name = max(scores, key=lambda item: item[0])
    print(
        f"  Selected {candidate_name}: {best_name} "
        f"(inner mean accuracy={best_score:.4f})"
    )
    return best_name


def build_classifier(name, probability=False):
    if name.startswith("logistic_regression_c="):
        c_value = float(name.split("=", maxsplit=1)[1])
        estimator = LogisticRegression(
            C=c_value,
            max_iter=2000,
            solver="lbfgs",
            random_state=42,
        )
    elif name.startswith("rbf_svm_c="):
        c_value = float(name.split("=", maxsplit=1)[1])
        estimator = SVC(
            C=c_value,
            kernel="rbf",
            gamma="scale",
            probability=probability,
            decision_function_shape="ovr",
        )
    else:
        raise ValueError(f"Unknown classifier configuration: {name}")
    return make_pipeline(StandardScaler(), estimator)


def evaluate_folds(features, labels, folds, class_names):
    results = []
    for fold in sorted(np.unique(folds)):
        train_mask = folds != fold
        test_mask = folds == fold
        selected_classifier = choose_classifier(
            features[train_mask],
            labels[train_mask],
            folds[train_mask],
            f"outer fold {fold}",
        )
        classifier = build_classifier(selected_classifier)
        classifier.fit(features[train_mask], labels[train_mask])
        predictions = classifier.predict(features[test_mask])
        class_scores = classifier.decision_function(features[test_mask])
        test_labels = labels[test_mask]

        fold_result = {
            "fold": int(fold),
            "accuracy": float(accuracy_score(test_labels, predictions)),
            "precision_macro": float(
                precision_score(test_labels, predictions, average="macro", zero_division=0)
            ),
            "recall_macro": float(
                recall_score(test_labels, predictions, average="macro", zero_division=0)
            ),
            "f1_macro": float(
                f1_score(test_labels, predictions, average="macro", zero_division=0)
            ),
            "roc_auc_ovr_macro": float(
                np.mean(
                    [
                        roc_auc_score(
                            test_labels == class_index,
                            class_scores[:, class_index],
                        )
                        for class_index in range(len(class_names))
                    ]
                )
            ),
            "selected_classifier": selected_classifier,
        }
        results.append(fold_result)
        print(
            f"Fold {fold}: accuracy={fold_result['accuracy']:.4f}, "
            f"macro F1={fold_result['f1_macro']:.4f}"
        )

    metric_names = (
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "roc_auc_ovr_macro",
    )
    summary = {
        f"mean_{metric}": float(np.mean([result[metric] for result in results]))
        for metric in metric_names
    }
    summary["fold_results"] = results
    return summary


def main():
    args = parse_args()
    metadata, audio_paths = load_esc50(args.dataset_dir)
    filenames = metadata["filename"].astype(str).tolist()
    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(metadata["category"].astype(str))
    folds = metadata["fold"].to_numpy()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    features = extract_features(
        audio_paths,
        filenames,
        args.batch_size,
        device,
        args.recompute_features,
    )
    metrics = evaluate_folds(
        features,
        labels,
        folds,
        label_encoder.classes_.tolist(),
    )
    metrics.update(
        {
            "model_id": MODEL_ID,
            "classifier_selection": (
                "Inner leave-one-training-fold-out accuracy selection among "
                "scaled logistic regression and RBF SVM"
            ),
            "feature_pooling": FEATURE_POOLING,
            "sample_rate": SAMPLE_RATE,
            "device": str(device),
        }
    )

    selected_names = [result["selected_classifier"] for result in metrics["fold_results"]]
    final_name = max(sorted(set(selected_names)), key=selected_names.count)
    print(f"Final classifier selected from fold results: {final_name}")
    final_classifier = build_classifier(
        final_name,
        probability=final_name.startswith("rbf_svm_"),
    )
    final_classifier.fit(features, labels)
    CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "classifier": final_classifier,
            "class_names": label_encoder.classes_.tolist(),
            "model_id": MODEL_ID,
            "sample_rate": SAMPLE_RATE,
            "feature_pooling": FEATURE_POOLING,
        },
        CLASSIFIER_PATH,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print(f"\nMean accuracy: {metrics['mean_accuracy']:.4f}")
    print(f"Mean macro F1: {metrics['mean_f1_macro']:.4f}")
    print(f"Saved metrics to {METRICS_PATH}")
    print(f"Saved classifier to {CLASSIFIER_PATH}")


if __name__ == "__main__":
    main()

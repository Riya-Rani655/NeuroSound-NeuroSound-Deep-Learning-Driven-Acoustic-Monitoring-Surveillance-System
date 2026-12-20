import argparse
import json
import os
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.svm import SVC
import torch

from panns_assets import PANN_CHECKPOINT_PATH, ensure_panns_assets


MODEL_ID = "PANNs-Cnn14-AudioSet"
SAMPLE_RATE = 32_000
DURATION_SECONDS = 5
NUM_SAMPLES = SAMPLE_RATE * DURATION_SECONDS
PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_DIR / "panns_results"
FEATURES_PATH = OUTPUT_DIR / "esc50_panns_cnn14_embeddings.npy"
FEATURES_METADATA_PATH = OUTPUT_DIR / "esc50_panns_cnn14_embeddings.json"
METRICS_PATH = OUTPUT_DIR / "esc50_panns_metrics.json"
CLASSIFIER_PATH = PROJECT_DIR / "models" / "panns_esc50_classifier.joblib"
CONFUSION_MATRIX_PATH = OUTPUT_DIR / "esc50_panns_confusion_matrix.csv"
FEATURE_VERSION = 1
INNER_VALIDATION_FRACTION = 0.25


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate AudioSet-pretrained PANNs CNN14 embeddings on ESC-50."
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
        help="Audio clips per PANNs inference batch; lower this if memory is limited.",
    )
    parser.add_argument(
        "--recompute-features",
        action="store_true",
        help="Ignore cached embeddings and extract them again.",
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

    if "fold" not in metadata.columns:
        filename_folds = metadata["filename"].astype(str).str.extract(
            r"^([1-5])-", expand=False
        )
        if filename_folds.isna().any():
            invalid_filename = metadata.loc[filename_folds.isna(), "filename"].iloc[0]
            raise ValueError(
                "Metadata has no 'fold' column and the fold could not be recovered "
                f"from the standard ESC-50 filename: {invalid_filename!r}"
            )
        metadata["fold"] = filename_folds.astype(int)
        print("Metadata has no 'fold' column; recovered official folds from filenames.")

    filenames = metadata["filename"].astype(str).tolist()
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
        and cache_metadata.get("filenames") == filenames
    )


def extract_embeddings(audio_paths, filenames, batch_size, device, recompute_features):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not recompute_features and cache_is_valid(filenames):
        print(f"Loading cached PANNs embeddings from {FEATURES_PATH}")
        return np.load(FEATURES_PATH)

    ensure_panns_assets()
    from panns_inference import AudioTagging

    print(f"Loading AudioSet-pretrained PANNs CNN14 on {device}")
    audio_tagger = AudioTagging(
        checkpoint_path=str(PANN_CHECKPOINT_PATH),
        device=str(device),
    )

    embeddings = []
    for start in range(0, len(audio_paths), batch_size):
        batch_paths = audio_paths[start : start + batch_size]
        batch_audio = np.stack([load_waveform(path) for path in batch_paths])
        _, batch_embeddings = audio_tagger.inference(batch_audio)
        embeddings.append(batch_embeddings.astype(np.float32, copy=False))

        completed = min(start + len(batch_paths), len(audio_paths))
        print(f"Extracted embeddings for {completed}/{len(audio_paths)} clips")

    features = np.concatenate(embeddings, axis=0)
    np.save(FEATURES_PATH, features)
    with FEATURES_METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "model_id": MODEL_ID,
                "sample_rate": SAMPLE_RATE,
                "feature_version": FEATURE_VERSION,
                "filenames": filenames,
            },
            file,
            indent=2,
        )
    return features


def classifier_candidates():
    candidates = []
    for c_value in (0.1, 1.0, 10.0, 100.0):
        candidates.append(
            (
                f"linear_svm_c={c_value:g}",
                make_pipeline(
                    StandardScaler(),
                    SVC(
                        C=c_value,
                        kernel="linear",
                        decision_function_shape="ovr",
                    ),
                ),
            )
        )
        candidates.append(
            (
                f"rbf_svm_c={c_value:g}",
                make_pipeline(
                    StandardScaler(),
                    SVC(
                        C=c_value,
                        kernel="rbf",
                        gamma="scale",
                        decision_function_shape="ovr",
                    ),
                ),
            )
        )
    return candidates


def choose_classifier(features, labels, random_state):
    splitter = StratifiedShuffleSplit(
        n_splits=3,
        test_size=INNER_VALIDATION_FRACTION,
        random_state=random_state,
    )
    scores = []
    for name, classifier in classifier_candidates():
        validation_scores = []
        for inner_train, inner_validation in splitter.split(features, labels):
            classifier.fit(features[inner_train], labels[inner_train])
            predictions = classifier.predict(features[inner_validation])
            validation_scores.append(
                accuracy_score(labels[inner_validation], predictions)
            )
        scores.append((float(np.mean(validation_scores)), name))

    best_score, best_name = max(scores, key=lambda item: item[0])
    print(f"  Selected {best_name} (inner mean accuracy={best_score:.4f})")
    return best_name


def build_classifier(name, probability=False):
    kernel, c_value = name.split("_svm_c=", maxsplit=1)
    classifier = SVC(
        C=float(c_value),
        kernel=kernel,
        gamma="scale",
        probability=probability,
        decision_function_shape="ovr",
    )
    return make_pipeline(StandardScaler(), classifier)


def evaluate_splits(features, labels, splits, class_count):
    results = []
    ensemble_classifiers = []
    combined_confusion = np.zeros((class_count, class_count), dtype=np.int64)
    for split_number, (train_indices, test_indices) in enumerate(splits, start=1):
        x_train, x_test = features[train_indices], features[test_indices]
        y_train, y_test = labels[train_indices], labels[test_indices]
        classifier_name = choose_classifier(x_train, y_train, 42 + split_number)
        classifier = build_classifier(classifier_name, probability=True)
        classifier.fit(x_train, y_train)
        ensemble_classifiers.append(classifier)
        predictions = classifier.predict(x_test)
        scores = classifier.decision_function(x_test)
        split_confusion = confusion_matrix(
            y_test, predictions, labels=np.arange(class_count)
        )
        combined_confusion += split_confusion

        result = {
            "fold": split_number,
            "train_samples": int(len(train_indices)),
            "test_samples": int(len(test_indices)),
            "train_samples_per_class": int(len(train_indices) // class_count),
            "test_samples_per_class": int(len(test_indices) // class_count),
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision_macro": float(
                precision_score(y_test, predictions, average="macro", zero_division=0)
            ),
            "recall_macro": float(
                recall_score(y_test, predictions, average="macro", zero_division=0)
            ),
            "f1_macro": float(
                f1_score(y_test, predictions, average="macro", zero_division=0)
            ),
            "roc_auc_ovr_macro": float(
                np.mean(
                    [
                        roc_auc_score(
                            y_test == class_index,
                            scores[:, class_index],
                        )
                        for class_index in range(class_count)
                    ]
                )
            ),
            "selected_classifier": classifier_name,
            "confusion_matrix": split_confusion.tolist(),
        }
        results.append(result)
        print(
            f"Fold {split_number}: accuracy={result['accuracy']:.4f}, "
            f"macro F1={result['f1_macro']:.4f}"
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
    return summary, ensemble_classifiers, combined_confusion


def main():
    args = parse_args()
    metadata, audio_paths = load_esc50(args.dataset_dir)
    filenames = metadata["filename"].astype(str).tolist()
    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(metadata["category"].astype(str))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_ids = metadata["fold"].to_numpy()
    observed_folds = sorted(np.unique(fold_ids).tolist())
    if observed_folds != [1, 2, 3, 4, 5]:
        raise ValueError(
            "Expected the five official ESC-50 folds numbered 1 through 5; "
            f"found {observed_folds}."
        )
    fold_class_counts = pd.crosstab(metadata["fold"], metadata["category"])
    if (
        fold_class_counts.shape[1] != len(label_encoder.classes_)
        or not np.all(fold_class_counts.to_numpy() == 8)
        or not np.all(metadata["category"].value_counts().to_numpy() == 40)
    ):
        raise ValueError(
            "Expected exactly 40 clips per class and 8 clips per class in each "
            "official test fold."
        )

    embeddings = extract_embeddings(
        audio_paths,
        filenames,
        args.batch_size,
        device,
        args.recompute_features,
    )
    splits = []
    for fold in sorted(np.unique(fold_ids)):
        test_indices = np.flatnonzero(fold_ids == fold)
        train_indices = np.flatnonzero(fold_ids != fold)
        splits.append((train_indices, test_indices))
    test_appearances = np.bincount(
        np.concatenate([test_indices for _, test_indices in splits]),
        minlength=len(metadata),
    )
    if not np.all(test_appearances == 1):
        raise ValueError(
            "The five official test folds must cover every dataset clip exactly once."
        )

    metrics, ensemble_classifiers, combined_confusion = evaluate_splits(
        embeddings,
        labels,
        splits,
        len(label_encoder.classes_),
    )
    metrics.update(
        {
            "model_id": MODEL_ID,
            "classifier_selection": (
                "Official ESC-50 folds; each fold's classifier selected by "
                "stratified validation splits drawn only from its training set"
            ),
            "feature_type": "PANNs CNN14 AudioSet pretrained clip embedding",
            "sample_rate": SAMPLE_RATE,
            "device": str(device),
            "evaluation_protocol": (
                "Official ESC-50 five-fold protocol: each clip is held out once; "
                "32 training and 8 test examples per class in each fold"
            ),
            "unique_test_samples": int(
                np.unique(np.concatenate([test for _, test in splits])).size
            ),
            "test_samples_appear_once": True,
            "combined_confusion_matrix": combined_confusion.tolist(),
        }
    )
    metrics["mean_roc_auc_ovr"] = metrics["mean_roc_auc_ovr_macro"]

    selected_names = [
        result["selected_classifier"] for result in metrics["fold_results"]
    ]
    final_name = max(sorted(set(selected_names)), key=selected_names.count)
    CLASSIFIER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "classifiers": ensemble_classifiers,
            "class_names": label_encoder.classes_.tolist(),
            "model_id": MODEL_ID,
            "sample_rate": SAMPLE_RATE,
            "ensemble_method": "mean probability across five repeated holdout models",
            "classifier_names": selected_names,
        },
        CLASSIFIER_PATH,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        combined_confusion,
        index=label_encoder.classes_,
        columns=label_encoder.classes_,
    ).to_csv(CONFUSION_MATRIX_PATH, index_label="true_class")
    with METRICS_PATH.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    print(f"\nMean accuracy: {metrics['mean_accuracy']:.4f}")
    print(f"Mean macro F1: {metrics['mean_f1_macro']:.4f}")
    print(f"Saved metrics to {METRICS_PATH}")
    print(f"Saved combined five-fold confusion matrix to {CONFUSION_MATRIX_PATH}")
    print(
        f"Saved {len(ensemble_classifiers)}-model ensemble "
        f"({final_name} majority setting) to {CLASSIFIER_PATH}"
    )


if __name__ == "__main__":
    main()

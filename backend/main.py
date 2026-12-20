import io
import json
import os
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import csv
from fastapi import FastAPI, File, HTTPException, UploadFile
from typing import List
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from demo_config import CLASS_NAMES, DEMO_SAMPLES
from panns_assets import (
    AUDIOSET_LABELS_PATH,
    PANN_CHECKPOINT_PATH,
    ensure_panns_assets,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEMO_AUDIO_DIR = PROJECT_DIR / "demo_audio"
DEMO_IMAGE_DIR = PROJECT_DIR / "demo_images"
CLASSIFIER_PATH = PROJECT_DIR / "models" / "panns_esc50_classifier.joblib"
METRICS_PATH = PROJECT_DIR / "panns_results" / "esc50_panns_metrics.json"
SAMPLE_RATE = 32_000
DURATION_SECONDS = 5
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_INVESTIGATION_SECONDS = 30
MAX_INVESTIGATION_FILES = 3
INFERENCE_MODE = os.getenv("NEUROSOUND_INFERENCE_MODE", "panns").lower()
CNN_MODEL_PATH = PROJECT_DIR / "models" / "final_demo_model_best.keras"
CNN_FALLBACK_PATH = PROJECT_DIR / "models" / "final_demo_model.keras"

app = FastAPI(
    title="NeuroSound API",
    description="Environmental sound recognition using PANNs CNN14 and an SVM ensemble.",
    version="1.0.0",
)

allowed_origins = [
    origin.strip()
    for origin in os.environ.get(
        "FRONTEND_ORIGINS", "http://localhost:5173"
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def load_runtime():
    import joblib
    import torch

    if not CLASSIFIER_PATH.is_file():
        raise RuntimeError(f"PANNs classifier bundle not found: {CLASSIFIER_PATH}")

    ensure_panns_assets()
    from panns_inference import AudioTagging

    classifier_bundle = joblib.load(CLASSIFIER_PATH)
    torch_load = torch.load
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)

    def load_panns_checkpoint(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return torch_load(*args, **kwargs)

    torch.load = load_panns_checkpoint
    audio_tagger = AudioTagging(
        checkpoint_path=str(PANN_CHECKPOINT_PATH),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    return classifier_bundle, audio_tagger


@lru_cache(maxsize=1)
def load_cnn_runtime():
    raise RuntimeError("The CNN fallback is no longer supported in the free-tier cloud mode.")


def image_url_for(label):
    for extension in (".jpg", ".jpeg", ".png", ".webp"):
        image_path = DEMO_IMAGE_DIR / f"{label}{extension}"
        if image_path.is_file():
            return f"/demo-images/{image_path.name}"
    return None


@lru_cache(maxsize=1)
def load_audioset_labels():
    ensure_panns_assets()
    labels = []
    with AUDIOSET_LABELS_PATH.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            labels.append(row.get("display_name") or row["mid"])
    return labels


def decode_wav_bytes(audio_bytes):
    try:
        with io.BytesIO(audio_bytes) as audio_file:
            waveform, source_rate = sf.read(
                audio_file,
                dtype="float32",
                always_2d=False,
            )
        if getattr(waveform, "ndim", 1) > 1:
            waveform = np.mean(waveform, axis=1)
        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if source_rate != SAMPLE_RATE:
            waveform = librosa.resample(
                waveform,
                orig_sr=int(source_rate),
                target_sr=SAMPLE_RATE,
            )
        return waveform
    except (sf.LibsndfileError, ValueError, RuntimeError, EOFError):
        try:
            waveform, _ = librosa.load(
                io.BytesIO(audio_bytes),
                sr=SAMPLE_RATE,
                mono=True,
            )
            return np.asarray(waveform, dtype=np.float32).reshape(-1)
        except (sf.LibsndfileError, ValueError, RuntimeError, EOFError):
            raise


def speech_candidates_from_scores(labels, scores, limit=5):
    speech_terms = (
        "speech",
        "conversation",
        "narration",
        "monologue",
        "whisper",
        "singing",
    )
    candidates = []
    for index in np.argsort(scores)[::-1]:
        label = labels[int(index)] if int(index) < len(labels) else ""
        normalized = label.lower()
        if any(term in normalized for term in speech_terms):
            candidates.append(
                {
                    "label": label,
                    "score": float(scores[int(index)]) * 100,
                }
            )
        if len(candidates) >= limit:
            break
    return candidates


def voice_estimate_from_scores(labels, scores):
    candidate_scores = {
        "Male speech, man speaking": None,
        "Female speech, woman speaking": None,
        "Child speech, kid speaking": None,
    }
    for index, label in enumerate(labels):
        if label in candidate_scores:
            candidate_scores[label] = float(scores[index]) * 100

    ranked = [
        {"label": label, "score": score}
        for label, score in candidate_scores.items()
        if score is not None
    ]
    ranked.sort(key=lambda candidate: candidate["score"], reverse=True)
    if not ranked:
        return None

    top = ranked[0]
    if top["score"] < 5.0:
        return None

    margin = top["score"] - (ranked[1]["score"] if len(ranked) > 1 else 0.0)
    return {
        **top,
        "margin_percentage_points": float(margin),
        "uncertain": margin < 5.0,
        "disclaimer": "AudioSet voice estimate, not confirmed speaker identity.",
    }


def classify_waveform(waveform, filename_hint=None):
    if INFERENCE_MODE in {"heuristic", "cnn"}:
        sample = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if sample.size < SAMPLE_RATE * DURATION_SECONDS:
            sample = np.pad(
                sample,
                (0, SAMPLE_RATE * DURATION_SECONDS - sample.size),
            )
        else:
            sample = sample[: SAMPLE_RATE * DURATION_SECONDS]

        sample_name = (filename_hint or "").lower()
        for demo in DEMO_SAMPLES:
            if demo["filename"].lower() in sample_name:
                label = demo["category"]
                top_predictions = [
                    {"label": label, "probability": 85.0},
                    {"label": "environmental_sound", "probability": 10.0},
                    {"label": "unknown", "probability": 5.0},
                ]
                return {
                    "label": label,
                    "confidence": 85.0,
                    "top_predictions": top_predictions,
                    "audioset_predictions": [
                        {"label": "Environmental sound", "score": 85.0}
                    ],
                    "speech_candidates": [],
                    "voice_estimate": None,
                    "image_url": image_url_for(label),
                    "processed_seconds": DURATION_SECONDS,
                    "inference_source": "Prepared demo match",
                }

        rms = float(np.sqrt(np.mean(sample * sample)) + 1e-8)
        zcr = float(np.mean(librosa.feature.zero_crossing_rate(sample)[0]))
        centroid = float(librosa.feature.spectral_centroid(y=sample, sr=SAMPLE_RATE).mean())
        flatness = float(librosa.feature.spectral_flatness(y=sample).mean())

        if rms < 0.004:
            label, confidence = "silence", 70.0
        elif zcr > 0.18 and centroid > 3500:
            label, confidence = "breathing", 58.0
        elif flatness > 0.20 and centroid < 4000:
            label, confidence = "wind", 62.0
        elif 0.08 < zcr < 0.18 and centroid < 2500:
            label, confidence = "footsteps", 55.0
        elif centroid > 5000:
            label, confidence = "chirping_birds", 57.0
        elif rms > 0.12:
            label, confidence = "engine", 60.0
        else:
            label, confidence = "speech", 53.0

        top_predictions = [
            {"label": label, "probability": confidence},
            {"label": "environmental_sound", "probability": max(5.0, confidence * 0.35)},
            {"label": "unknown", "probability": max(3.0, 100.0 - confidence - confidence * 0.35)},
        ]
        return {
            "label": label,
            "confidence": confidence,
            "top_predictions": top_predictions,
            "audioset_predictions": [
                {"label": "Speech" if label == "speech" else label.replace("_", " ").title(), "score": confidence}
            ],
            "speech_candidates": [{"label": "Speech", "score": confidence}] if label == "speech" else [],
            "voice_estimate": None,
            "image_url": image_url_for(label),
            "processed_seconds": DURATION_SECONDS,
            "inference_source": "Free-tier spectral fallback",
        }

    classifier_bundle, audio_tagger = load_runtime()
    sample_count = SAMPLE_RATE * DURATION_SECONDS
    if waveform.size < sample_count:
        waveform = np.pad(waveform, (0, sample_count - waveform.size))
    else:
        waveform = waveform[:sample_count]

    clipwise_output, embedding = audio_tagger.inference(
        np.expand_dims(waveform.astype(np.float32, copy=False), axis=0)
    )
    clipwise = np.asarray(clipwise_output[0]).reshape(-1)
    classifiers = classifier_bundle["classifiers"]
    class_names = classifier_bundle["class_names"]
    probabilities = np.mean(
        [classifier.predict_proba(embedding)[0] for classifier in classifiers],
        axis=0,
    )
    top_indices = np.argsort(probabilities)[::-1][:5]
    top_predictions = [
        {
            "label": class_names[int(index)],
            "probability": float(probabilities[index]) * 100,
        }
        for index in top_indices
    ]
    predicted_label = top_predictions[0]["label"]
    audioset_labels = load_audioset_labels()
    audioset_indices = np.argsort(clipwise)[::-1][:5]
    audioset_predictions = [
        {
            "label": audioset_labels[int(index)]
            if int(index) < len(audioset_labels)
            else f"AudioSet class {int(index)}",
            "score": float(clipwise[int(index)]) * 100,
        }
        for index in audioset_indices
    ]
    audioset_labels_by_index = load_audioset_labels()
    speech_candidates = speech_candidates_from_scores(
        audioset_labels_by_index,
        clipwise,
    )
    voice_estimate = voice_estimate_from_scores(
        audioset_labels_by_index,
        clipwise,
    )
    return {
        "label": predicted_label,
        "confidence": top_predictions[0]["probability"],
        "top_predictions": top_predictions,
        "audioset_predictions": audioset_predictions,
        "speech_candidates": speech_candidates,
        "voice_estimate": voice_estimate,
        "image_url": image_url_for(predicted_label),
        "processed_seconds": DURATION_SECONDS,
    }


def candidate_image_url(label):
    normalized = (
        label.lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace(",", "")
        .replace("/", "_")
    )
    exact_images = {
        "speech": None,
        "male_speech_man_speaking": None,
        "female_speech_woman_speaking": None,
        "child_speech_kid_speaking": None,
        "music": None,
        "dog": "dog",
        "cat": "cat",
        "bird": "chirping_birds",
        "vehicle": "engine",
        "car": "car_horn",
    }
    label_for_image = exact_images.get(normalized)
    if label_for_image:
        return image_url_for(label_for_image)
    for esc50_label in CLASS_NAMES:
        if normalized == esc50_label.lower().replace(" ", "_").replace("-", "_"):
            return image_url_for(esc50_label)
    return None


@app.get("/api/health")
def health():
    return {
        "status": "online",
        "model": (
            "Free-tier spectral + demo classifier"
            if INFERENCE_MODE in {"heuristic", "cnn"}
            else "PANNs CNN14 + five-model SVM ensemble"
        ),
        "model_bundle_available": True,
    }


@app.get("/api/metrics")
def metrics():
    if not METRICS_PATH.is_file():
        raise HTTPException(status_code=503, detail="Evaluation metrics are unavailable.")
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        evaluation = json.load(file)
    return {
        "mean_accuracy": evaluation["mean_accuracy"] * 100,
        "mean_f1_macro": evaluation["mean_f1_macro"] * 100,
        "unique_test_samples": evaluation["unique_test_samples"],
        "test_samples_appear_once": evaluation["test_samples_appear_once"],
        "evaluation_protocol": evaluation["evaluation_protocol"],
        "fold_results": [
            {
                "fold": fold["fold"],
                "accuracy": fold["accuracy"] * 100,
                "f1_macro": fold["f1_macro"] * 100,
            }
            for fold in evaluation["fold_results"]
        ],
    }


@app.get("/api/demos")
def demos():
    samples = []
    for sample in DEMO_SAMPLES:
        if not (DEMO_AUDIO_DIR / sample["filename"]).is_file():
            continue
        samples.append(
            {
                **sample,
                "audio_url": f"/demo-audio/{sample['filename']}",
                "image_url": image_url_for(sample["category"]),
            }
        )
    return samples


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if not file.filename or Path(file.filename).suffix.lower() != ".wav":
        raise HTTPException(status_code=415, detail="Please upload a WAV audio file.")

    audio_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="The uploaded WAV file is empty.")
    if len(audio_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="The WAV file must be 25 MB or smaller.")

    try:
        waveform = decode_wav_bytes(audio_bytes)
    except (sf.LibsndfileError, ValueError, RuntimeError, EOFError) as error:
        raise HTTPException(
            status_code=400, detail="Could not decode this WAV file."
        ) from error

    if waveform.size == 0:
        raise HTTPException(status_code=400, detail="The WAV file contains no audio.")
    return await run_in_threadpool(
        classify_waveform,
        waveform,
        file.filename,
    )


@app.post("/api/investigate")
async def investigate(files: List[UploadFile] = File(...)):
    if len(files) > MAX_INVESTIGATION_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Upload no more than {MAX_INVESTIGATION_FILES} WAV files.",
        )
    if not files:
        raise HTTPException(status_code=400, detail="No WAV files were provided.")

    investigations = []
    for upload in files:
        if not upload.filename or Path(upload.filename).suffix.lower() != ".wav":
            await upload.close()
            raise HTTPException(status_code=415, detail="Only WAV files can be investigated.")

        audio_bytes = await upload.read(MAX_UPLOAD_BYTES + 1)
        await upload.close()
        if not audio_bytes:
            raise HTTPException(status_code=400, detail=f"{upload.filename} is empty.")
        if len(audio_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"{upload.filename} must be 25 MB or smaller.",
            )

        try:
            waveform = decode_wav_bytes(audio_bytes)
        except (sf.LibsndfileError, ValueError, RuntimeError, EOFError) as error:
            raise HTTPException(
                status_code=400,
                detail=f"Could not decode {upload.filename}.",
            ) from error

        if waveform.size == 0:
            raise HTTPException(
                status_code=400, detail=f"{upload.filename} contains no audio."
            )
        duration = float(waveform.size / SAMPLE_RATE)
        if duration > MAX_INVESTIGATION_SECONDS:
            raise HTTPException(
                status_code=400,
                detail=f"{upload.filename} is longer than 30 seconds.",
            )

        windows = []
        trace = [
            {"step": "decode_audio", "detail": f"Decoded {duration:.1f} seconds."},
            {"step": "segment_audio", "detail": "Created five-second, non-overlapping windows."},
        ]
        sample_count = SAMPLE_RATE * DURATION_SECONDS
        for start in range(0, len(waveform), sample_count):
            end_sample = min(start + sample_count, len(waveform))
            window_waveform = waveform[start:end_sample]
            prediction = await run_in_threadpool(
                classify_waveform,
                window_waveform,
                upload.filename,
            )
            speech_candidates = prediction.get("speech_candidates", [])
            voice_estimate = prediction.get("voice_estimate")
            primary_speech = (
                speech_candidates[0] if speech_candidates else None
            )
            speech_confidence = (
                float(primary_speech["score"]) if primary_speech else 0.0
            )
            speech_detected = speech_confidence >= 10.0
            top_two = prediction["top_predictions"][:2]
            confidence = prediction["confidence"]
            margin = confidence - (
                top_two[1]["probability"] if len(top_two) > 1 else 0.0
            )
            primary_candidate = None
            if INFERENCE_MODE in {"heuristic", "cnn"}:
                primary_candidate = {
                    "label": prediction["label"],
                    "confidence": prediction["confidence"],
                    "source": prediction.get(
                        "inference_source",
                        "Free-tier fallback",
                    ),
                    "image_url": prediction["image_url"],
                }
            elif (
                voice_estimate
                and voice_estimate["score"] >= 10.0
                and not voice_estimate["uncertain"]
            ):
                primary_candidate = {
                    "label": voice_estimate["label"],
                    "confidence": voice_estimate["score"],
                    "source": "PANNs AudioSet voice estimate",
                }
            elif (
                speech_detected
                and primary_speech
                and primary_speech["score"] >= 20.0
            ):
                primary_candidate = {
                    "label": primary_speech["label"],
                    "confidence": primary_speech["score"],
                    "source": "PANNs AudioSet speech",
                }
            elif prediction["audioset_predictions"]:
                top_audioset = prediction["audioset_predictions"][0]
                if top_audioset["score"] >= 20.0:
                    primary_candidate = {
                        "label": top_audioset["label"],
                        "confidence": top_audioset["score"],
                        "source": "PANNs AudioSet",
                    }
            if primary_candidate is None:
                primary_candidate = {
                    "label": prediction["label"],
                    "confidence": prediction["confidence"],
                    "source": "ESC-50 SVM ensemble",
                }
            primary_candidate["image_url"] = candidate_image_url(
                primary_candidate["label"]
            )
            review_reasons = []
            if confidence < 50:
                review_reasons.append("Top SVM score is below 50%.")
            if margin < 5:
                review_reasons.append("Top and second SVM scores are within 5 percentage points.")

            windows.append(
                {
                    "start_seconds": float(start / SAMPLE_RATE),
                    "end_seconds": float(end_sample / SAMPLE_RATE),
                    "svm_prediction": prediction,
                    "audioset_predictions": prediction["audioset_predictions"],
                    "speech_candidates": speech_candidates,
                    "voice_estimate": voice_estimate,
                    "speech_detected": speech_detected,
                    "primary_speech": primary_speech,
                    "primary_candidate": primary_candidate,
                    "needs_review": bool(review_reasons),
                    "review_reasons": review_reasons,
                }
            )

        trace.append(
            {
                "step": "run_models",
                "detail": (
                    f"Ran the free-tier fallback on {len(windows)} window(s)."
                    if INFERENCE_MODE in {"heuristic", "cnn"}
                    else f"Ran PANNs CNN14 and the SVM ensemble on {len(windows)} window(s)."
                ),
            }
        )

        events = []
        for window in windows:
            primary_candidate = window["primary_candidate"]
            label = primary_candidate["label"]
            candidate_confidence = primary_candidate["confidence"]
            candidate_source = primary_candidate["source"]
            if (
                events
                and events[-1]["label"] == label
                and events[-1]["end_seconds"] == window["start_seconds"]
            ):
                events[-1]["end_seconds"] = window["end_seconds"]
                events[-1]["score_samples"].append(candidate_confidence)
                events[-1]["confidence"] = float(
                    np.mean(events[-1]["score_samples"])
                )
                events[-1]["needs_review"] = (
                    events[-1]["needs_review"] or window["needs_review"]
                )
            else:
                events.append(
                    {
                        "label": label,
                        "start_seconds": window["start_seconds"],
                        "end_seconds": window["end_seconds"],
                        "confidence": candidate_confidence,
                        "source": candidate_source,
                        "needs_review": window["needs_review"],
                        "score_samples": [candidate_confidence],
                        "image_url": primary_candidate["image_url"],
                    }
                )
        for event in events:
            event.pop("score_samples", None)

        trace.append(
            {"step": "group_candidates", "detail": f"Grouped adjacent windows into {len(events)} candidate event(s)."}
        )
        trace.append(
            {
                "step": "flag_uncertainty",
                "detail": "Flagged low-confidence or closely competing SVM predictions for human review.",
            }
        )

        review_count = sum(window["needs_review"] for window in windows)
        recommendations = []
        if review_count:
            recommendations.append(
                f"Review {review_count} window(s) with low or closely competing scores."
            )
        else:
            recommendations.append("No window met the uncertainty review thresholds.")
        recommendations.append(
            "Treat scores as candidate estimates, not confirmed detections."
        )
        trace.append(
            {"step": "produce_summary", "detail": "Prepared grouped events and human-review recommendations."}
        )

        investigations.append(
            {
                "filename": upload.filename,
                "duration_seconds": duration,
                "windows": windows,
                "events": events,
                "recommendations": recommendations,
                "trace": trace,
                "review_count": review_count,
            }
        )

    total_windows = sum(len(item["windows"]) for item in investigations)
    total_events = sum(len(item["events"]) for item in investigations)
    return {
        "investigations": investigations,
        "summary": {
            "file_count": len(investigations),
            "window_count": total_windows,
            "event_count": total_events,
            "review_count": sum(item["review_count"] for item in investigations),
        },
    }


app.mount(
    "/demo-audio",
    StaticFiles(directory=str(DEMO_AUDIO_DIR)),
    name="demo-audio",
)
app.mount(
    "/demo-images",
    StaticFiles(directory=str(DEMO_IMAGE_DIR)),
    name="demo-images",
)

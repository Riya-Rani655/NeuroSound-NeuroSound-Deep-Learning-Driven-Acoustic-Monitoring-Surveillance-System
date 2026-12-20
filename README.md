# NeuroSound: Deep Learning-Driven Acoustic Monitoring & Surveillance System

## Live Deployment

- **Web application:** https://neurosound-web.onrender.com
- **Backend API documentation:** https://neurosound-api.onrender.com/docs

NeuroSound is an environmental-audio analysis project built around ESC-50 and AudioSet-pretrained PANNs CNN14. PANNs extracts 2048-dimensional embeddings and provides broad AudioSet sound categories, while a five-model SVM ensemble classifies audio across 50 ESC-50 categories.

The primary React + FastAPI interface supports WAV uploads, prepared demo clips, browser microphone recording, five-second window analysis, human-review flags, PANNs/ESC-50 candidate scores, audio playback, CSV/PDF exports, and Day/Night themes.

NeuroSound is a bounded deterministic analysis workflow, not an autonomous LLM agent. It does not transcribe speech, identify specific speakers, separate overlapping sound sources, or confirm detections. Scores are model estimates and require human interpretation.

## Results

The PANNs + SVM experiment achieved **92.15% mean accuracy** and **92.01% mean macro F1** under ESC-50's official five-fold protocol. Each of the 2,000 clips is tested exactly once. These numbers average the scores of the individual fold classifiers on their respective held-out folds; they are not an independent evaluation of the probability-averaged app ensemble.

The evaluation report, fold metrics, and aggregate confusion matrix are in `panns_results/`.

## Included

- `app.py` - Streamlit app entrypoint
- `demo_config.py` - class names and prepared demo samples
- `demo_audio/` - 15 prepared demo WAV files
- `demo_images/` - representative demo images
- `models/` - PANNs SVM bundle and saved CNN fallback models
- `cnn_results.json` - current evaluation metrics displayed by the app
- `cnn_results_final_79.json` - previously reported baseline metrics
- `panns_results/` - PANNs fold metrics, confusion matrix, and Excel report
- `poster/` - project poster in PDF and editable PowerPoint formats
- `PANNS_CNN14_ALGORITHM_AND_ARCHITECTURE.pdf` - PANNs CNN14 architecture documentation

The PANNs SVM bundle (`models/panns_esc50_classifier.joblib`, about 75 MB) is included so the deployed app can use PANNs. The ESC-50 audio dataset, pretrained PANNs checkpoint, and extracted feature caches are not included. On startup, the app downloads the AudioSet labels CSV and roughly 312 MB checkpoint to the user's home cache if they are missing, so the first startup can take longer and requires internet access.

Large model, image, audio, PDF, presentation, workbook, and `.keras` files are managed with Git LFS. Clone with Git LFS installed:

```powershell
git lfs install
git clone https://github.com/Riya-Rani655/NeuroSound-NeuroSound-Deep-Learning-Driven-Acoustic-Monitoring-Surveillance-System.git
cd NeuroSound-NeuroSound-Deep-Learning-Driven-Acoustic-Monitoring-Surveillance-System
git lfs pull
```

## Retrain the multi-kernel model

Set `ESC50_DIR` to the folder containing the ESC-50 `meta` and `audio` directories, then run:

```powershell
$env:ESC50_DIR = "C:\path\to\ESC-50"
python esc50_cnn_train.py
```

The script runs five-fold evaluation with a separate validation split for early stopping, writes updated metrics to `cnn_results.json`, and saves the deployment model to `models/final_demo_model_best.keras`. The Streamlit app loads that model automatically. The checked-in model and metrics remain unchanged until training completes. Compare the new cross-validation metrics with the old baseline before claiming an improvement; the architecture alone does not guarantee higher accuracy.

## Train an ESC-50 classifier with mHuBERT-147

This is a separate alternative to the 2D CNN. It loads the pretrained mHuBERT encoder, extracts frozen features from mono 16 kHz audio using temporal mean-and-standard-deviation pooling, and evaluates scaled logistic-regression and RBF-SVM classifiers. Hyperparameters are selected within the training folds before each held-out ESC-50 fold is scored. It does not fine-tune mHuBERT or replace the CNN in the Streamlit app.

Install dependencies in your project environment and point to the ESC-50 root folder:

```powershell
python -m pip install -r requirements.txt
$env:ESC50_DIR = "C:\path\to\ESC-50"
python mhubert_esc50_train.py
```

The dataset folder must contain `meta\esc50.csv` and `audio\`. The first run downloads the pretrained checkpoint and extracts all audio features; later runs reuse the cached features in `mhubert_results\`. If you ran an older version that used mean-only pooling, the new feature format is detected and extracted again automatically. Use `python mhubert_esc50_train.py --batch-size 1` if memory is limited, or add `--recompute-features` to force a fresh extraction. The script writes cross-validation metrics to `mhubert_results\esc50_mhubert_metrics.json` and the final all-data classifier to `models\mhubert_esc50_classifier.joblib`.

The mHuBERT-147 checkpoint is licensed CC-BY-NC-SA-4.0. Review its terms before redistributing or using it commercially. Evaluate this speech-pretrained encoder on environmental sounds rather than assuming it will outperform the CNN.

## Evaluate AudioSet-pretrained PANNs on ESC-50 and run the ensemble app

PANNs CNN14 is pretrained for AudioSet audio-event classification. This experiment extracts its 2048-dimensional clip embeddings from mono 32 kHz audio, then trains five linear/RBF SVM classifiers using ESC-50's official five folds. Each fold trains on 32 clips and tests on 8 clips per class. The test folds are disjoint, so every clip is tested exactly once. Individual confusion matrices and their summed matrix are saved. The app uses the five saved models as an ensemble by averaging their class probabilities. PANNs itself is not fine-tuned.

For the detailed CNN14 architecture, SVM workflow, fold protocol, and measured results, see [PANNS_CNN14_ALGORITHM_AND_ARCHITECTURE.md](./PANNS_CNN14_ALGORITHM_AND_ARCHITECTURE.md).

Install the requirements, set the ESC-50 root folder, and run:

```powershell
python -m pip install -r requirements.txt
$env:ESC50_DIR = "C:\path\to\ESC-50"
python panns_esc50_train.py --batch-size 2
```

The first training run downloads the AudioSet checkpoint and extracts embeddings for all clips; subsequent runs reuse `panns_results\esc50_panns_cnn14_embeddings.npy`. Reduce the batch size to 1 if memory is limited, or use `--recompute-features` to extract again. The script evaluates the official folds and saves the five fold models to `models\panns_esc50_classifier.joblib`. The reported 92.15% mean accuracy and 92.01% mean macro F1 are from each model's own held-out fold; they are not an independent evaluation of the five-model probability-averaging app ensemble.

## Interactive React + FastAPI app

The React frontend in `frontend/` connects to the FastAPI service in `backend/`, which runs PANNs CNN14 and the five-model ESC-50 SVM ensemble.

Current NeuroSound features include:

- WAV upload or browser microphone recording
- Up to three investigations, with 25 MB and 30 seconds per WAV file
- Five-second, non-overlapping window analysis
- Top PANNs AudioSet candidates and top-five ESC-50 predictions
- Broad male/female/child voice estimates with uncertainty labels
- Candidate event grouping and timestamped window review
- Deterministic low-confidence and close-score review flags
- Audio playback for uploaded and recorded files
- CSV and PDF investigation reports
- Day and Night interface themes
- Prepared demo clips and official ESC-50 fold metrics

Install the Python dependencies once:

```powershell
python -m pip install -r requirements.txt
```

In the first PowerShell terminal, start the model API from the project root:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

In a second terminal, start the React app:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The API documentation is available at `http://127.0.0.1:8000/docs`. On the first prediction, the API downloads the AudioSet labels and PANNs checkpoint if they are not already cached.

For online hosting, deploy the React frontend and FastAPI backend as separate services. Set `VITE_API_BASE_URL` in the frontend to the public API URL, and set `FRONTEND_ORIGINS` in the backend to the frontend's origin. The existing Streamlit app remains available separately.

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment

Push this folder to a GitHub repository and deploy it on Streamlit Community Cloud with:

- Repository: your GitHub repo
- Branch: `main`
- Entrypoint file: `app.py`

### Render and Hugging Face deployment files

This repository includes `render.yaml` for a Render Blueprint containing the FastAPI backend and Vite frontend services. The Hugging Face demo entrypoint is under `huggingface/`.

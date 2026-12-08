# PHISHGUARD AI

Intelligent Phishing URL & Malicious Screenshot Detection System

This repository contains a full‑stack web application built with:
- **Frontend**: HTML5, CSS3, vanilla JavaScript, Chart.js, Font Awesome.
- **Backend**: Python 3.11+, FastAPI, Uvicorn, SQLAlchemy, Pydantic, JWT, bcrypt.
- **Machine Learning**: Random Forest for URL classification, EfficientNetB0 (TensorFlow/Keras) for screenshot classification.
- **Database**: MySQL (SQLAlchemy ORM).

The project is organized into the following structure:
```
phishguard_ai/
├─ backend/
│  └─ app/
│     ├─ main.py
│     ├─ config.py
│     ├─ database.py
│     ├─ models.py
│     ├─ schemas.py
│     ├─ dependencies.py
│     ├─ routers/
│     └─ services/
│        └─ ml/
│           ├─ url_feature_extractor.py
│           ├─ screenshot_preprocessor.py
│           └─ model_loader.py
│
├─ training/
│  ├─ train_url_model.py
│  ├─ train_image_model.py
│  └─ evaluate_models.py
│
├─ frontend/
│  ├─ index.html
│  ├─ login.html
│  ├─ register.html
│  ├─ dashboard.html
│  ├─ url-scanner.html
│  ├─ screenshot-scanner.html
│  ├─ combined-analysis.html
│  ├─ history.html
│  ├─ profile.html
│  ├─ css/
│  └─ js/
│
├─ database/
│  └─ schema.sql
│
├─ requirements.txt
└─ .env.example
```

The folder structure is now in place. The next steps will add core backend files, training script placeholders, frontend skeletons, and documentation.

## Run locally

```powershell
python -m pip install -r requirements.txt
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. The application uses SQLite by default and creates `phishguard.db` automatically.

## Train the classifiers

The repository does not include trained model weights. The screenshot endpoint uses an EfficientNetB0 binary classifier. To train it, provide labeled images in the documented format:

```
python -m pip install -r requirements.txt
python training/download_image_dataset.py
python training/train_image_model.py --data dataset/phishing-screenshots
```

The downloader pins the dataset revision. The dataset card describes it as intended for defensive security research and education; it also notes that screenshot content may be subject to third-party rights. Review the [dataset card](https://huggingface.co/datasets/shresthsamyak/phishing-website-screenshots) and local requirements before using it, and do not redistribute the downloaded screenshots. The training code reads the dataset metadata, uses a site-grouped validation split and class weighting for its phishing/legitimate imbalance, and reports validation PR-AUC, precision, and recall.

Alternatively, pass a folder with `legitimate/` and `phishing/` subfolders. The trained model is saved to `backend/models/screenshot_classifier.keras` by default.

The URL endpoint uses the existing rule-based detector until a trained model is available. To train the Random Forest URL classifier, provide a UTF-8 CSV with `url` and `label` columns; labels may be `0`/`1`, `legitimate`/`phishing`, or `benign`/`malicious`:

```powershell
python training/train_url_model.py --data path\to\labeled-urls.csv
```

The trainer uses a host-separated validation split and reports ROC-AUC, precision, and recall. Its output defaults to `backend/models/url_classifier.joblib`. Set `URL_CLASSIFIER_MODEL` to use a different model path. Keep the training data representative and independently verify model performance before relying on predictions; a model result does not guarantee a URL is safe.

For phishing examples, download PhishTank's [verified online phishing URL CSV](https://data.phishtank.com/data/online-valid.csv). PhishTank recommends registering for an application key for regular downloads; see its [developer instructions](https://phishtank.org/developer_info.php). For candidate benign domains, Tranco provides a [downloadable top-sites list](https://tranco-list.eu/top-1m.csv.zip). Tranco ranks popular domains and does not guarantee that each domain is safe, so verify/filter these labels before treating them as legitimate training examples. Convert the chosen examples into the `url,label` CSV format expected by the trainer.

For screenshot training, the project can download the publicly hosted [Phishing Website Screenshots dataset](https://huggingface.co/datasets/shresthsamyak/phishing-website-screenshots) (8,370 images, about 5.8 GB). The dataset card notes that screenshot content may be subject to third-party rights; review it before downloading or using the data, and do not redistribute downloaded screenshots.

Set `IMAGE_CLASSIFIER_MODEL` to override the image model path. The authenticated `POST /api/scan/image` endpoint accepts a JPEG, PNG, or WebP file in the `file` multipart field (up to 10 MB). TensorFlow 2.20 is used for Python 3.13 compatibility. Do not treat model output as a guarantee that a site is safe.

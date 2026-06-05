# AI Video Authenticity Detector

A Django-based final-year project that analyzes uploaded videos and classifies them as:

- Raw Footage
- Edited / Manipulated
- Face Deepfake
- AI Generated Video
- Inconclusive

## Features

- Video upload page
- Frame extraction using OpenCV
- Face detection and face crop extraction
- Multi-class authenticity scoring
- Frame-wise risk graph
- Class probability chart
- Forensic signal chart
- Suspicious frame preview
- Analysis history
- Django admin panel
- Model efficiency checker
- Real model integration guide

## Setup on macOS / Windows

```bash
cd ai_video_authenticity_detector
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python manage.py makemigrations
python manage.py migrate
python manage.py createsuperuser
python manage.py runserver
```

On Windows:

```bash
.venv\Scripts\activate
python manage.py runserver
```

Open:

```text
http://127.0.0.1:8000/
```

## Important Note

The project runs immediately with a deterministic demo forensic engine. It is **model-ready**, but the demo engine is not a trained deepfake/AI-video model.

For final submission accuracy, connect a real trained model in:

```text
detector/ml_model/predictor.py
```

## Efficiency Evaluation

Create this dataset structure:

```text
test_dataset/
    raw_footage/
    edited_or_manipulated/
    face_deepfake/
    ai_generated_video/
```

Run:

```bash
python evaluate_model_efficiency.py --dataset test_dataset --output evaluation_results
```

Generated files:

- `predictions.csv`
- `confusion_matrix.csv`
- `metrics_summary.txt`

Use these values in your report and presentation.

## Best Real Model Upgrade

Recommended stack:

- EfficientNet-B0 or XceptionNet for face deepfake detection
- CNN + LSTM / TimeSformer / Video Swin Transformer for AI-generated video classification
- FaceForensics++ + Celeb-DF for deepfake training
- Additional raw, edited, and AI-generated video samples for multi-class classification

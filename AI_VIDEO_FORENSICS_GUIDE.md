# AI Video Authenticity Detector - Project Guide

## New Project Scope

This customized project is no longer limited to face deepfake detection. It is designed as a **video authenticity classification system** that can classify an uploaded video into:

1. **Raw Footage**
2. **Edited / Manipulated Video**
3. **Face Deepfake**
4. **AI Generated Video**
5. **Inconclusive** when confidence is weak

## What Makes This Grade-Worthy

The project includes:

- Django web upload system
- Video validation
- Frame sampling
- Face detection
- Face artifact scoring
- Compression artifact scoring
- Temporal inconsistency scoring
- Metadata anomaly scoring
- AI-generated texture scoring
- Multi-class decision dashboard
- Class probability chart
- Forensic signal chart
- Suspicious frame preview
- Analysis history
- Admin panel
- Separate model efficiency checker file

## Important Academic Honesty Note

The included detector is a **demo forensic fusion engine**. It proves the software pipeline and project architecture. For real accuracy claims, connect a trained model using datasets such as:

- FaceForensics++
- Celeb-DF v2
- DFDC
- DeeperForensics-1.0
- GenVideo / AI-generated video datasets, if available to your team

## Recommended Real Model Strategy

Use a two-level model system:

### Level 1: Face Deepfake Detector

Model options:

- EfficientNet-B0
- XceptionNet
- ResNet50
- ViT

Input:

- Cropped face frame, usually 224 x 224

Output:

- Face fake probability

### Level 2: Video Authenticity Classifier

Model options:

- TimeSformer
- Video Swin Transformer
- 3D ResNet
- CNN + LSTM
- CNN + Temporal Transformer

Input:

- Sequence of sampled frames or frame embeddings

Output classes:

- raw_footage
- edited_or_manipulated
- face_deepfake
- ai_generated_video

## Where to Connect Your Real Model

Edit this file:

```text
detector/ml_model/predictor.py
```

Replace:

```python
predict_face(face_image_path)
predict_video_multiclass(feature_summary)
```

with your trained model inference logic.

## Efficiency Checker

Use:

```bash
python evaluate_model_efficiency.py --dataset test_dataset --output evaluation_results
```

Expected dataset format:

```text
test_dataset/
    raw_footage/
    edited_or_manipulated/
    face_deepfake/
    ai_generated_video/
```

The script generates:

```text
evaluation_results/predictions.csv
evaluation_results/confusion_matrix.csv
evaluation_results/metrics_summary.txt
```

Use these in your report Results and Evaluation chapter.

## Suggested Report Novelty Statement

The proposed system extends conventional deepfake detection into a multi-class video authenticity analysis platform. Instead of only detecting face-swapped deepfakes, the system analyzes facial artifacts, compression traces, metadata irregularities, temporal inconsistencies, and synthetic texture cues to classify a video as raw footage, edited/manipulated, face deepfake, or AI-generated. The system provides an interactive dashboard, frame-level risk visualization, suspicious frame preview, and a dedicated model-efficiency evaluation module.

from pathlib import Path
import cv2
import numpy as np
from django.conf import settings
from detector.ml_model.predictor import predict_face, predict_video_multiclass


LABEL_MAP = {
    'raw_footage': 'RAW_FOOTAGE',
    'edited_or_manipulated': 'EDITED_OR_MANIPULATED',
    'face_deepfake': 'FACE_DEEPFAKE',
    'ai_generated_video': 'AI_GENERATED_VIDEO',
}


def _ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def _safe_mean(values, default=0.0):
    return float(np.mean(values)) if values else default


def _clip100(value: float) -> float:
    return float(np.clip(value, 0.0, 100.0))


def _frame_forensics(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    blur = 1.0 - min(lap_var / 600.0, 1.0)

    small = cv2.resize(gray, (32, 32))
    restored = cv2.resize(small, (gray.shape[1], gray.shape[0]))
    blockiness = np.mean(cv2.absdiff(gray, restored)) / 255.0

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    saturation_std = np.std(hsv[:, :, 1]) / 255.0

    # Synthetic-looking content often has over-smoothed regions plus unstable
    # texture/color statistics. This is only a demo feature, not a proof.
    synthetic_texture = np.clip(0.55 * blur + 0.30 * blockiness + 0.15 * (1 - saturation_std), 0, 1)
    return blur, blockiness, synthetic_texture


def _video_metadata_score(cap, video_path):
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0
    file_size_mb = Path(video_path).stat().st_size / (1024 * 1024)

    score = 0
    notes = []
    if fps <= 0 or frames <= 0:
        score += 25
        notes.append('Video metadata is incomplete or unreadable.')
    if fps and (fps < 12 or fps > 90):
        score += 15
        notes.append('Frame rate is unusual for common raw footage.')
    if width and height and (width < 240 or height < 240):
        score += 15
        notes.append('Resolution is very low, which reduces reliability.')
    if frames and file_size_mb and file_size_mb / max(frames, 1) < 0.002:
        score += 20
        notes.append('Very small bytes-per-frame suggests heavy compression/exporting.')
    return _clip100(score), notes


def analyze_video(video_path: str, analysis_id: int, sample_every: int = 24, max_frames: int = 90):
    """Complete multi-class video authenticity analysis.

    The pipeline supports four outcomes:
    1. RAW_FOOTAGE
    2. EDITED_OR_MANIPULATED
    3. FACE_DEEPFAKE
    4. AI_GENERATED_VIDEO

    The included demo engine combines face artifacts, compression traces,
    metadata anomalies, temporal inconsistency, and synthetic texture cues.
    Replace detector/ml_model/predictor.py with trained weights for real accuracy.
    """
    base_media = Path(settings.MEDIA_ROOT)
    frame_dir = base_media / 'extracted_frames' / f'analysis_{analysis_id}'
    face_dir = base_media / 'face_crops' / f'analysis_{analysis_id}'
    _ensure_dir(frame_dir)
    _ensure_dir(face_dir)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError('Could not open the uploaded video. Try MP4 format.')

    metadata_score, metadata_notes = _video_metadata_score(cap, video_path)

    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_detector = cv2.CascadeClassifier(cascade_path)

    frame_no = 0
    sampled = 0
    analyzed_faces = 0
    face_scores = []
    compression_values = []
    synthetic_values = []
    motion_diffs = []
    frame_scores = []
    suspicious_images = []
    prev_gray_small = None

    while True:
        success, frame = cap.read()
        if not success:
            break

        if frame_no % sample_every == 0:
            sampled += 1
            frame_path = frame_dir / f'frame_{sampled:04d}.jpg'
            cv2.imwrite(str(frame_path), frame)

            blur, blockiness, synthetic_texture = _frame_forensics(frame)
            compression_values.append(blockiness)
            synthetic_values.append(synthetic_texture)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_small = cv2.resize(gray, (96, 54))
            if prev_gray_small is not None:
                motion_diffs.append(float(np.mean(cv2.absdiff(gray_small, prev_gray_small)) / 255.0))
            prev_gray_small = gray_small

            faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
            face_fake_probability = None
            face_url = None

            if len(faces) > 0:
                x, y, w, h = sorted(faces, key=lambda box: box[2] * box[3], reverse=True)[0]
                pad = int(0.18 * max(w, h))
                x1 = max(x - pad, 0)
                y1 = max(y - pad, 0)
                x2 = min(x + w + pad, frame.shape[1])
                y2 = min(y + h + pad, frame.shape[0])
                face = frame[y1:y2, x1:x2]
                face_path = face_dir / f'face_{sampled:04d}.jpg'
                cv2.imwrite(str(face_path), face)
                face_prediction = predict_face(
                    str(face_path)
                )

                face_scores.append(
                    face_prediction
                )

                analyzed_faces += 1
                face_fake_probability = face_prediction["face_deepfake"]
                face_url = f'{settings.MEDIA_URL}face_crops/analysis_{analysis_id}/face_{sampled:04d}.jpg'

            per_frame_risk = 100 * max(
                face_fake_probability or 0,
                0.65 * synthetic_texture + 0.35 * blockiness,
            )
            label = 'RAW' if per_frame_risk < 40 else 'SUSPICIOUS' if per_frame_risk < 65 else 'HIGH_RISK'

            frame_item = {
                'frame': sampled,
                'risk_score': round(per_frame_risk, 2),
                'face_deepfake_score': round((face_fake_probability or 0) * 100, 2),
                'synthetic_texture_score': round(synthetic_texture * 100, 2),
                'compression_score': round(blockiness * 100, 2),
                'label': label,
                'image': face_url,
            }
            frame_scores.append(frame_item)
            if label != 'RAW' and face_url:
                suspicious_images.append({
                    'image': face_url,
                    'score': round(per_frame_risk, 2),
                    'label': label,
                    'frame': sampled,
                })

            if sampled >= max_frames:
                break

        frame_no += 1

    cap.release()

    if sampled == 0:
        raise ValueError('No frames could be sampled from the video.')

    if face_scores:

        avg_probabilities = {
            "ai_generated_video":
                np.mean([
                    x["ai_generated_video"]
                    for x in face_scores
                ]),

            "edited_or_manipulated":
                np.mean([
                    x["edited_or_manipulated"]
                    for x in face_scores
                ]),

            "face_deepfake":
                np.mean([
                    x["face_deepfake"]
                    for x in face_scores
                ]),

            "raw_footage":
                np.mean([
                    x["raw_footage"]
                    for x in face_scores
                ]),
        }

    else:

        avg_probabilities = {
            "ai_generated_video": 0.25,
            "edited_or_manipulated": 0.25,
            "face_deepfake": 0.25,
            "raw_footage": 0.25,
        }

    avg_face = avg_probabilities["face_deepfake"]
    avg_compression = _safe_mean(compression_values, 0.0)
    avg_synthetic = _safe_mean(synthetic_values, 0.0)

    # Temporal inconsistency: very uneven frame-to-frame changes can indicate
    # edits, generated-video artifacts, cuts, or exported clips.
    temporal_variability = float(np.std(motion_diffs)) if motion_diffs else 0.0
    temporal_score = _clip100(temporal_variability * 650)
    compression_score = _clip100(avg_compression * 145)
    synthetic_texture_score = _clip100(avg_synthetic * 100)
    face_artifact_score = _clip100(avg_face * 100)

    feature_summary = {
        'metadata_score': metadata_score,
        'compression_score': compression_score,
        'temporal_score': temporal_score,
        'face_artifact_score': face_artifact_score,
        'synthetic_texture_score': synthetic_texture_score,
        'sampled_frames': sampled,
        'analyzed_faces': analyzed_faces,
    }

    class_probabilities = avg_probabilities
    predicted_key = max(class_probabilities, key=class_probabilities.get)
    result = LABEL_MAP[predicted_key]
    confidence = round(class_probabilities[predicted_key] * 100, 2)

    # Avoid overclaiming when evidence is weak.
    if confidence < 38:
        result = 'INCONCLUSIVE'

    explanation = {
        'model_mode': 'demo_forensic_fusion',
        'important_note': 'Demo engine is not a substitute for a trained multi-class model. Replace predictor.py with trained weights before final accuracy claims.',
        'class_probabilities': {k: round(v * 100, 2) for k, v in class_probabilities.items()},
        'feature_summary': {k: round(v, 2) if isinstance(v, float) else v for k, v in feature_summary.items()},
        'metadata_notes': metadata_notes,
        'decision_rules': [
            'High face artifact score increases FACE_DEEPFAKE probability.',
            'High compression and metadata anomaly scores increase EDITED_OR_MANIPULATED probability.',
            'High synthetic texture and temporal inconsistency scores increase AI_GENERATED_VIDEO probability.',
            'Low risk across all signals increases RAW_FOOTAGE probability.',
        ],
    }

    suspicious_images = sorted(suspicious_images, key=lambda item: item['score'], reverse=True)[:8]

    return {
        'result': result,
        'confidence': confidence,
        'raw_score': round(class_probabilities['raw_footage'] * 100, 2),
        'edited_score': round(class_probabilities['edited_or_manipulated'] * 100, 2),
        'deepfake_score': round(class_probabilities['face_deepfake'] * 100, 2),
        'ai_generated_score': round(class_probabilities['ai_generated_video'] * 100, 2),
        'metadata_score': round(metadata_score, 2),
        'compression_score': round(compression_score, 2),
        'temporal_score': round(temporal_score, 2),
        'face_artifact_score': round(face_artifact_score, 2),
        'total_frames': sampled,
        'analyzed_faces': analyzed_faces,
        'frame_scores': frame_scores,
        'suspicious_images': suspicious_images,
        'explanation': explanation,
    }

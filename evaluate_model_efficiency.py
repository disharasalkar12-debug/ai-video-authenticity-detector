"""
Model Efficiency Checker for AI Video Authenticity Detector
----------------------------------------------------------
This script evaluates the detector on a labeled test dataset and produces:
- accuracy
- per-class precision, recall, F1-score
- confusion matrix CSV
- prediction report CSV
- average processing time per video

Expected dataset structure:

test_dataset/
    raw_footage/
        video1.mp4
    edited_or_manipulated/
        video2.mp4
    face_deepfake/
        video3.mp4
    ai_generated_video/
        video4.mp4

Run:
    python evaluate_model_efficiency.py --dataset test_dataset --output evaluation_results

Notes:
- This uses the same analyzer used by the Django app.
- In demo mode, metrics are only for pipeline testing.
- After connecting a trained model, use this file to prove model efficiency.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

# Make Django settings available because analyze_video uses MEDIA_ROOT.
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'deepfake_detector.settings')

import django  # noqa: E402

django.setup()

from detector.utils.video_processor import analyze_video  # noqa: E402

VALID_CLASSES = [
    'raw_footage',
    'edited_or_manipulated',
    'face_deepfake',
    'ai_generated_video',
]
DJANGO_TO_DATASET = {
    'RAW_FOOTAGE': 'raw_footage',
    'EDITED_OR_MANIPULATED': 'edited_or_manipulated',
    'FACE_DEEPFAKE': 'face_deepfake',
    'AI_GENERATED_VIDEO': 'ai_generated_video',
    'INCONCLUSIVE': 'inconclusive',
    'FAILED': 'failed',
}
VIDEO_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def collect_videos(dataset: Path):
    items = []
    for label in VALID_CLASSES:
        folder = dataset / label
        if not folder.exists():
            print(f'Warning: missing folder {folder}')
            continue
        for path in sorted(folder.rglob('*')):
            if path.suffix.lower() in VIDEO_EXTENSIONS:
                items.append((label, path))
    return items


def compute_metrics(y_true, y_pred):
    labels = VALID_CLASSES + ['inconclusive', 'failed']
    matrix = {true: {pred: 0 for pred in labels} for true in VALID_CLASSES}
    for true, pred in zip(y_true, y_pred):
        if pred not in labels:
            pred = 'failed'
        matrix[true][pred] += 1

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = safe_div(correct, len(y_true))

    per_class = {}
    for cls in VALID_CLASSES:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p == cls)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cls and p == cls)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cls and p != cls)
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)
        per_class[cls] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': sum(1 for t in y_true if t == cls),
        }

    macro_f1 = safe_div(sum(v['f1'] for v in per_class.values()), len(per_class))
    return accuracy, macro_f1, per_class, matrix


def save_outputs(output_dir: Path, rows, accuracy, macro_f1, per_class, matrix):
    output_dir.mkdir(parents=True, exist_ok=True)

    with (output_dir / 'predictions.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'video_path', 'actual_label', 'predicted_label', 'confidence',
            'raw_score', 'edited_score', 'deepfake_score', 'ai_generated_score',
            'processing_time_seconds', 'status'
        ])
        writer.writeheader()
        writer.writerows(rows)

    matrix_labels = VALID_CLASSES + ['inconclusive', 'failed']
    with (output_dir / 'confusion_matrix.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['actual/predicted'] + matrix_labels)
        for actual in VALID_CLASSES:
            writer.writerow([actual] + [matrix[actual][pred] for pred in matrix_labels])

    with (output_dir / 'metrics_summary.txt').open('w') as f:
        f.write('AI Video Authenticity Detector - Efficiency Report\n')
        f.write('=' * 58 + '\n')
        f.write(f'Total videos tested: {len(rows)}\n')
        f.write(f'Accuracy: {accuracy:.4f}\n')
        f.write(f'Macro F1-score: {macro_f1:.4f}\n')
        if rows:
            avg_time = sum(float(r['processing_time_seconds']) for r in rows) / len(rows)
            f.write(f'Average processing time/video: {avg_time:.3f} seconds\n')
        f.write('\nPer-class metrics:\n')
        for cls, values in per_class.items():
            f.write(
                f"{cls}: precision={values['precision']:.4f}, "
                f"recall={values['recall']:.4f}, f1={values['f1']:.4f}, "
                f"support={values['support']}\n"
            )
        f.write('\nImportant note: demo mode validates the pipeline only. Real academic metrics must be reported after trained model integration.\n')


def main():
    parser = argparse.ArgumentParser(description='Evaluate model efficiency on labeled video folders.')
    parser.add_argument('--dataset', required=True, help='Path to labeled test dataset folder')
    parser.add_argument('--output', default='evaluation_results', help='Output folder for CSV and summary files')
    parser.add_argument('--sample-every', type=int, default=24, help='Analyze every Nth frame')
    parser.add_argument('--max-frames', type=int, default=90, help='Maximum sampled frames per video')
    args = parser.parse_args()

    dataset = Path(args.dataset)
    if not dataset.exists():
        raise SystemExit(f'Dataset folder not found: {dataset}')

    videos = collect_videos(dataset)
    if not videos:
        raise SystemExit('No videos found. Check the expected folder structure and file extensions.')

    rows = []
    y_true, y_pred = [], []

    for index, (actual, video_path) in enumerate(videos, start=1):
        print(f'[{index}/{len(videos)}] Testing {video_path}')
        started = time.time()
        status = 'ok'
        try:
            result = analyze_video(str(video_path), analysis_id=900000 + index,
                                   sample_every=args.sample_every, max_frames=args.max_frames)
            predicted = DJANGO_TO_DATASET.get(result['result'], 'failed')
            row = {
                'video_path': str(video_path),
                'actual_label': actual,
                'predicted_label': predicted,
                'confidence': result.get('confidence', 0),
                'raw_score': result.get('raw_score', 0),
                'edited_score': result.get('edited_score', 0),
                'deepfake_score': result.get('deepfake_score', 0),
                'ai_generated_score': result.get('ai_generated_score', 0),
                'processing_time_seconds': round(time.time() - started, 3),
                'status': status,
            }
        except Exception as exc:
            predicted = 'failed'
            row = {
                'video_path': str(video_path),
                'actual_label': actual,
                'predicted_label': predicted,
                'confidence': 0,
                'raw_score': 0,
                'edited_score': 0,
                'deepfake_score': 0,
                'ai_generated_score': 0,
                'processing_time_seconds': round(time.time() - started, 3),
                'status': f'failed: {exc}',
            }

        rows.append(row)
        y_true.append(actual)
        y_pred.append(predicted)

    accuracy, macro_f1, per_class, matrix = compute_metrics(y_true, y_pred)
    save_outputs(Path(args.output), rows, accuracy, macro_f1, per_class, matrix)

    print('\nEvaluation complete.')
    print(f'Accuracy: {accuracy:.4f}')
    print(f'Macro F1-score: {macro_f1:.4f}')
    print(f'Results saved in: {Path(args.output).resolve()}')


if __name__ == '__main__':
    main()

from django.db import models


class VideoAnalysis(models.Model):
    """Stores one uploaded video's forensic analysis summary."""

    RESULT_CHOICES = [
        ('RAW_FOOTAGE', 'Raw Footage'),
        ('EDITED_OR_MANIPULATED', 'Edited / Manipulated'),
        ('FACE_DEEPFAKE', 'Face Deepfake'),
        ('AI_GENERATED_VIDEO', 'AI Generated Video'),
        ('INCONCLUSIVE', 'Inconclusive'),
        ('FAILED', 'Failed'),
    ]

    video = models.FileField(upload_to='uploaded_videos/')
    uploaded_at = models.DateTimeField(auto_now_add=True)

    result = models.CharField(max_length=40, choices=RESULT_CHOICES, blank=True)
    confidence = models.FloatField(default=0.0)

    # Multi-class authenticity scores. Each is 0-100.
    raw_score = models.FloatField(default=0.0)
    edited_score = models.FloatField(default=0.0)
    deepfake_score = models.FloatField(default=0.0)
    ai_generated_score = models.FloatField(default=0.0)

    # Explainability / forensic sub-scores. Each is 0-100.
    metadata_score = models.FloatField(default=0.0)
    compression_score = models.FloatField(default=0.0)
    temporal_score = models.FloatField(default=0.0)
    face_artifact_score = models.FloatField(default=0.0)

    total_frames = models.IntegerField(default=0)
    analyzed_faces = models.IntegerField(default=0)
    processing_time = models.FloatField(default=0.0)
    error_message = models.TextField(blank=True)

    frame_scores_json = models.JSONField(default=list, blank=True)
    suspicious_images_json = models.JSONField(default=list, blank=True)
    explanation_json = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ['-uploaded_at']

    def __str__(self):
        return f'{self.video.name} - {self.result or "Pending"}'

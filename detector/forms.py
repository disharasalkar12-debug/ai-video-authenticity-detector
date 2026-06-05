from pathlib import Path
from django import forms
from django.conf import settings
from .models import VideoAnalysis


class VideoUploadForm(forms.ModelForm):
    class Meta:
        model = VideoAnalysis
        fields = ['video']
        widgets = {
            'video': forms.FileInput(attrs={
                'class': 'form-control form-control-lg',
                'accept': 'video/mp4,video/quicktime,video/x-msvideo,video/x-matroska,video/webm',
            })
        }

    def clean_video(self):
        video = self.cleaned_data['video']
        ext = Path(video.name).suffix.lower()
        if ext not in settings.ALLOWED_VIDEO_EXTENSIONS:
            raise forms.ValidationError('Unsupported video format. Use MP4, MOV, AVI, MKV, or WEBM.')
        max_size = settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024
        if video.size > max_size:
            raise forms.ValidationError(f'Video is too large. Maximum size is {settings.MAX_UPLOAD_SIZE_MB} MB.')
        return video

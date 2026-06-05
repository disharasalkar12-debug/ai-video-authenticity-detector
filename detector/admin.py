from django.contrib import admin
from .models import VideoAnalysis


@admin.register(VideoAnalysis)
class VideoAnalysisAdmin(admin.ModelAdmin):
    list_display = ('id', 'video', 'result', 'confidence', 'uploaded_at', 'processing_time')
    list_filter = ('result', 'uploaded_at')
    search_fields = ('video',)
    readonly_fields = ('uploaded_at', 'processing_time')

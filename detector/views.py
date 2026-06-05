import time
from django.shortcuts import get_object_or_404, redirect, render
from django.contrib import messages
from .forms import VideoUploadForm
from .models import VideoAnalysis
from .utils.video_processor import analyze_video


def home(request):
    recent = VideoAnalysis.objects.all()[:5]
    return render(request, 'detector/home.html', {'recent': recent})


def upload_video(request):
    if request.method == 'POST':
        form = VideoUploadForm(request.POST, request.FILES)
        if form.is_valid():
            analysis = form.save()
            started = time.time()
            try:
                result = analyze_video(analysis.video.path, analysis.id)
                analysis.result = result['result']
                analysis.confidence = result['confidence']
                analysis.raw_score = result['raw_score']
                analysis.edited_score = result['edited_score']
                analysis.deepfake_score = result['deepfake_score']
                analysis.ai_generated_score = result['ai_generated_score']
                analysis.metadata_score = result['metadata_score']
                analysis.compression_score = result['compression_score']
                analysis.temporal_score = result['temporal_score']
                analysis.face_artifact_score = result['face_artifact_score']
                analysis.total_frames = result['total_frames']
                analysis.analyzed_faces = result['analyzed_faces']
                analysis.frame_scores_json = result['frame_scores']
                analysis.suspicious_images_json = result['suspicious_images']
                analysis.explanation_json = result['explanation']
            except Exception as exc:
                analysis.result = 'FAILED'
                analysis.error_message = str(exc)
                messages.error(request, f'Analysis failed: {exc}')
            finally:
                analysis.processing_time = round(time.time() - started, 2)
                analysis.save()
            return redirect('detector:result', pk=analysis.pk)
    else:
        form = VideoUploadForm()
    return render(request, 'detector/upload.html', {'form': form})


def result_detail(request, pk):
    analysis = get_object_or_404(VideoAnalysis, pk=pk)
    return render(request, 'detector/result.html', {'analysis': analysis})


def history(request):
    analyses = VideoAnalysis.objects.all()
    return render(request, 'detector/history.html', {'analyses': analyses})

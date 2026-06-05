from django.urls import path
from . import views

app_name = 'detector'

urlpatterns = [
    path('', views.home, name='home'),
    path('upload/', views.upload_video, name='upload'),
    path('result/<int:pk>/', views.result_detail, name='result'),
    path('history/', views.history, name='history'),
]

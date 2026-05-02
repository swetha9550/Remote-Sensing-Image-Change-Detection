from django.urls import path
from . import views

app_name = 'change_detection'

urlpatterns = [
    path('upload/', views.upload_images_view, name='upload'),
    path('process/<int:job_id>/', views.process_change_detection, name='process'),
    path('results/<int:job_id>/', views.results_view, name='results'),
    path('history/', views.history_view, name='history'),
]

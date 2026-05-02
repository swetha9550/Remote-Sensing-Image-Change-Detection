from django.urls import path
from . import views

app_name = 'datasets'

urlpatterns = [
    path('upload/', views.dataset_upload_view, name='upload'),
    path('list/', views.dataset_list_view, name='list'),
]
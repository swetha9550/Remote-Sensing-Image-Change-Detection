from django.urls import path
from . import views

app_name = 'admin_panel'

urlpatterns = [
    path('dashboard/', views.admin_dashboard_view, name='dashboard'),
    path('datasets/', views.dataset_management_view, name='datasets'),
    path('training/', views.model_training_view, name='model_training'),
    path('start-training/', views.start_training_view, name='start_training'),
    path('live-training/', views.live_training_view, name='live_training'),
    path('training-status-api/', views.training_status_api, name='training_status_api'),
    path('metrics/', views.performance_metrics_view, name='metrics'),
    path('logs/', views.system_logs_view, name='logs'),
    path('all-results/', views.all_results_view, name='all_results'),
    path('seed-demo-data/', views.seed_demo_data, name='seed_demo_data'),
]

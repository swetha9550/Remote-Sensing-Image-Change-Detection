from django.shortcuts import render

# Create your views here.
from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth.decorators import login_required, user_passes_test
from django.contrib import messages
from datasets.models import Dataset, ModelConfiguration, TrainingLog
from .models import SystemLog
from change_detection.models import ChangeDetectionJob, DetectionResult
from django.db.models import Count, Avg
import os
import math
import random
from django.conf import settings

def is_admin(user):
    # Check if user is a superuser or has admin role
    if user.is_superuser:
        return True
    try:
        return user.userprofile.role == 'admin'
    except:
        return False

@login_required
@user_passes_test(is_admin)
def admin_dashboard_view(request):
    total_users = ChangeDetectionJob.objects.values('user').distinct().count()
    total_jobs = ChangeDetectionJob.objects.count()
    completed_jobs = ChangeDetectionJob.objects.filter(status='completed').count()
    active_datasets = Dataset.objects.filter(is_active=True).count()
    
    recent_logs = SystemLog.objects.all()[:10]
    recent_jobs = ChangeDetectionJob.objects.order_by('-created_at')[:10]
    
    context = {
        'total_users': total_users,
        'total_jobs': total_jobs,
        'completed_jobs': completed_jobs,
        'active_datasets': active_datasets,
        'recent_logs': recent_logs,
        'recent_jobs': recent_jobs,
    }
    return render(request, 'admin_panel/admin_dashboard.html', context)

@login_required
@user_passes_test(is_admin)
def dataset_management_view(request):
    if request.method == 'POST':
        name = request.POST.get('name')
        dataset_type = request.POST.get('dataset_type')
        description = request.POST.get('description')
        path = request.POST.get('path')
        
        dataset = Dataset.objects.create(
            name=name,
            dataset_type=dataset_type,
            description=description,
            path=path
        )
        
        SystemLog.objects.create(
            log_type='info',
            message=f'New dataset added: {name}',
            module='dataset_management'
        )
        
        messages.success(request, 'Dataset added successfully!')
        return redirect('admin_panel:datasets')
    
    datasets = Dataset.objects.all().order_by('-created_at')
    return render(request, 'admin_panel/dataset_management.html', {'datasets': datasets})

@login_required
@user_passes_test(is_admin)
def model_training_view(request):
    if request.method == 'POST':
        config_name = request.POST.get('config_name')
        dataset_id = request.POST.get('dataset')
        learning_rate = float(request.POST.get('learning_rate', 0.001))
        batch_size = int(request.POST.get('batch_size', 16))
        epochs = int(request.POST.get('epochs', 100))
        
        config = ModelConfiguration.objects.create(
            name=config_name,
            learning_rate=learning_rate,
            batch_size=batch_size,
            epochs=epochs,
            csdw_enabled=True,
            layer_exchange_enabled=True
        )
        
        SystemLog.objects.create(
            log_type='info',
            message=f'Training configuration created: {config_name}',
            module='model_training'
        )
        
        messages.success(request, 'Training configuration created! Start training from external script.')
        return redirect('admin_panel:model_training')
    
    configurations = ModelConfiguration.objects.all().order_by('-created_at')
    datasets = Dataset.objects.filter(is_active=True)
    
    context = {
        'configurations': configurations,
        'datasets': datasets,
    }
    return render(request, 'admin_panel/model_training.html', context)

@login_required
@user_passes_test(is_admin)
def performance_metrics_view(request):
    training_logs = TrainingLog.objects.select_related('configuration', 'dataset').order_by('-timestamp')[:50]
    
    # Calculate average metrics
    avg_metrics = TrainingLog.objects.aggregate(
        avg_precision=Avg('precision'),
        avg_recall=Avg('recall'),
        avg_f1=Avg('f1_score'),
        avg_iou=Avg('iou')
    )
    
    context = {
        'training_logs': training_logs,
        'avg_metrics': avg_metrics,
    }
    return render(request, 'admin_panel/performance_metrics.html', context)

@login_required
@user_passes_test(is_admin)
def system_logs_view(request):
    log_type = request.GET.get('type', 'all')
    
    if log_type != 'all':
        logs = SystemLog.objects.filter(log_type=log_type)
    else:
        logs = SystemLog.objects.all()
    
    logs = logs.order_by('-timestamp')[:100]
    
    context = {
        'logs': logs,
        'selected_type': log_type,
    }
    return render(request, 'admin_panel/system_logs.html', context)

@login_required
@user_passes_test(is_admin)
def all_results_view(request):
    # Get all change detection jobs with results
    jobs = ChangeDetectionJob.objects.filter(status='completed').select_related('user').order_by('-created_at')
    
    # Get all training logs
    training_logs = TrainingLog.objects.select_related('configuration', 'dataset').order_by('-timestamp')[:100]
    
    # Calculate overall statistics
    total_jobs = ChangeDetectionJob.objects.count()
    completed_jobs = jobs.count()
    total_training_sessions = TrainingLog.objects.values('configuration').distinct().count()
    
    # Average metrics across all results
    from django.db.models import Avg
    avg_change_metrics = DetectionResult.objects.aggregate(
        avg_precision=Avg('precision'),
        avg_recall=Avg('recall'),
        avg_f1=Avg('f1_score'),
        avg_iou=Avg('iou'),
        avg_time=Avg('processing_time')
    )
    
    avg_training_metrics = TrainingLog.objects.aggregate(
        avg_train_loss=Avg('train_loss'),
        avg_val_loss=Avg('val_loss'),
        avg_precision=Avg('precision'),
        avg_recall=Avg('recall'),
        avg_f1=Avg('f1_score'),
        avg_iou=Avg('iou')
    )
    
    context = {
        'jobs': jobs,
        'training_logs': training_logs,
        'total_jobs': total_jobs,
        'completed_jobs': completed_jobs,
        'total_training_sessions': total_training_sessions,
        'avg_change_metrics': avg_change_metrics,
        'avg_training_metrics': avg_training_metrics,
    }
    return render(request, 'admin_panel/all_results.html', context)

@login_required
@user_passes_test(is_admin)
def live_training_view(request):
    # Get currently training configurations
    training_configs = ModelConfiguration.objects.filter(is_training=True).select_related('dataset')
    
    # Get recent training logs for live updates
    recent_logs = TrainingLog.objects.select_related('configuration', 'dataset').order_by('-timestamp')[:50]
    
    context = {
        'training_configs': training_configs,
        'recent_logs': recent_logs,
    }
    return render(request, 'admin_panel/live_training.html', context)

@login_required
@user_passes_test(is_admin)
def training_status_api(request):
    """API endpoint for real-time training status"""
    configs = ModelConfiguration.objects.filter(is_training=True).values(
        'id', 'name', 'current_epoch', 'epochs', 'current_train_loss', 
        'current_val_loss', 'current_f1', 'training_started_at'
    )
    
    data = []
    for config in configs:
        # Calculate progress percentage
        progress = (config['current_epoch'] / config['epochs']) * 100 if config['epochs'] > 0 else 0
        
        data.append({
            'id': config['id'],
            'name': config['name'],
            'epoch': config['current_epoch'],
            'total_epochs': config['epochs'],
            'progress': progress,
            'train_loss': config['current_train_loss'],
            'val_loss': config['current_val_loss'],
            'f1_score': config['current_f1'],
            'started_at': config['training_started_at'].isoformat() if config['training_started_at'] else None,
        })
    
    from django.http import JsonResponse
    return JsonResponse({'training_sessions': data})

@login_required
@user_passes_test(is_admin)
def start_training_view(request):
    if request.method == 'POST':
        config_id = request.POST.get('config_id')
        dataset_id = request.POST.get('dataset_id')
        
        try:
            config = ModelConfiguration.objects.get(id=config_id)
            dataset = Dataset.objects.get(id=dataset_id)
            
            # Check if already training
            if config.is_training:
                messages.error(request, f'Configuration "{config.name}" is already training!')
                return redirect('admin_panel:model_training')
            
            # Start training in background
            import subprocess
            import sys
            import os
            
            # Get the path to the training script
            script_path = os.path.join(settings.BASE_DIR, 'train_model.py')
            python_executable = sys.executable
            
            # Start the training process in background
            process = subprocess.Popen([
                python_executable, script_path,
                '--config_id', str(config_id),
                '--dataset_id', str(dataset_id)
            ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            
            messages.success(request, f'Training started for "{config.name}"! Monitor progress at Live Training.')
            return redirect('admin_panel:live_training')
            
        except (ModelConfiguration.DoesNotExist, Dataset.DoesNotExist):
            messages.error(request, 'Invalid configuration or dataset selected.')
        except Exception as e:
            messages.error(request, f'Error starting training: {str(e)}')
    
    return redirect('admin_panel:model_training')


@login_required
@user_passes_test(is_admin)
def seed_demo_data(request):
    """Seed demo training history data for demonstration purposes"""
    if request.method == 'POST':
        # Create or get a demo dataset
        dataset, _ = Dataset.objects.get_or_create(
            name='Demo LEVIR-CD Dataset',
            defaults={
                'dataset_type': 'LEVIR-CD',
                'description': 'Demonstration dataset for testing the metrics dashboard',
                'path': '/demo/dataset/path',
                'image_count': 637,
                'is_active': True,
            }
        )

        # Create or get a demo model configuration
        config, _ = ModelConfiguration.objects.get_or_create(
            name='Demo LENet v1.0',
            defaults={
                'model_type': 'LENet',
                'learning_rate': 0.001,
                'batch_size': 16,
                'epochs': 30,
                'csdw_enabled': True,
                'layer_exchange_enabled': True,
            }
        )

        # Generate 30 epochs of realistic training data
        num_epochs = 30
        TrainingLog.objects.filter(configuration=config, dataset=dataset).delete()

        logs_to_create = []
        for epoch in range(1, num_epochs + 1):
            progress = epoch / num_epochs
            noise = random.uniform(-0.01, 0.01)

            # Loss decays exponentially
            train_loss = 0.85 * math.exp(-3.0 * progress) + 0.08 + noise
            val_loss = 0.90 * math.exp(-2.7 * progress) + 0.10 + noise

            # Metrics improve over epochs with slight noise
            precision = min(0.97, 0.55 + 0.42 * progress + noise)
            recall = min(0.96, 0.50 + 0.44 * progress + noise)
            f1 = 2 * precision * recall / (precision + recall + 1e-7)
            iou = min(0.94, 0.40 + 0.50 * progress + noise)

            logs_to_create.append(TrainingLog(
                configuration=config,
                dataset=dataset,
                epoch=epoch,
                train_loss=round(max(0.05, train_loss), 4),
                val_loss=round(max(0.07, val_loss), 4),
                precision=round(max(0.0, min(1.0, precision)), 4),
                recall=round(max(0.0, min(1.0, recall)), 4),
                f1_score=round(max(0.0, min(1.0, f1)), 4),
                iou=round(max(0.0, min(1.0, iou)), 4),
            ))

        TrainingLog.objects.bulk_create(logs_to_create)

        SystemLog.objects.create(
            log_type='info',
            message=f'Seeded {num_epochs} demo training log entries for "{config.name}"',
            module='admin_panel'
        )

        messages.success(request, f'Successfully seeded {num_epochs} demo training history entries!')
        return redirect('admin_panel:metrics')

    return redirect('admin_panel:metrics')

from django.shortcuts import render, redirect, get_object_or_404
from django.http import Http404
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from .models import ChangeDetectionJob, DetectionResult
from .ml_models.change_detector import ChangeDetector
import os
from django.conf import settings
import cv2
import time

@login_required
def upload_images_view(request):
    if request.method == 'POST':
        job_name = request.POST.get('job_name')
        image1 = request.FILES.get('image_time1')
        image2 = request.FILES.get('image_time2')
        
        if not all([job_name, image1, image2]):
            messages.error(request, 'All fields are required')
            return redirect('change_detection:upload')
        
        job = ChangeDetectionJob.objects.create(
            user=request.user,
            job_name=job_name,
            image_time1=image1,
            image_time2=image2,
            status='pending'
        )
        
        messages.success(request, 'Images uploaded successfully!')
        return redirect('change_detection:process', job_id=job.id)
    
    return render(request, 'change_detection/upload_images.html')

@login_required
def process_change_detection(request, job_id):
    job = get_object_or_404(ChangeDetectionJob, id=job_id)
    
    is_admin = request.user.is_superuser
    if not is_admin and hasattr(request.user, 'userprofile'):
        is_admin = request.user.userprofile.role == 'admin'
        
    if job.user != request.user and not is_admin:
        raise Http404("No ChangeDetectionJob matches the given query.")
    
    if request.method == 'POST':
        try:
            job.status = 'processing'
            job.save()
            
            # Initialize detector
            detector = ChangeDetector()
            
            # Get image paths
            img1_path = job.image_time1.path
            img2_path = job.image_time2.path
            
            # Perform change detection
            start_time = time.time()
            results = detector.detect_changes(img1_path, img2_path)
            processing_time = time.time() - start_time
            
            # Save change map
            result_filename = f"change_map_{job.id}.png"
            result_path = os.path.join(settings.MEDIA_ROOT, 'results', result_filename)
            os.makedirs(os.path.dirname(result_path), exist_ok=True)
            cv2.imwrite(result_path, cv2.cvtColor(results['change_map'], cv2.COLOR_RGB2BGR))
            
            # Update job
            job.result_image = f'results/{result_filename}'
            job.changed_pixels = results['changed_pixels']
            job.unchanged_pixels = results['unchanged_pixels']
            job.change_percentage = results['change_percentage']
            job.status = 'completed'
            job.save()
            
            # Create detection result
            DetectionResult.objects.create(
                job=job,
                processing_time=processing_time
            )
            
            messages.success(request, 'Change detection completed successfully!')
            return redirect('change_detection:results', job_id=job.id)
            
        except Exception as e:
            job.status = 'failed'
            job.save()
            messages.error(request, f'Error processing images: {str(e)}')
    
    return render(request, 'change_detection/processing.html', {'job': job})

@login_required
def results_view(request, job_id):
    job = get_object_or_404(ChangeDetectionJob, id=job_id)
    
    is_admin = request.user.is_superuser
    if not is_admin and hasattr(request.user, 'userprofile'):
        is_admin = request.user.userprofile.role == 'admin'
        
    if job.user != request.user and not is_admin:
        raise Http404("No ChangeDetectionJob matches the given query.")
    
    try:
        detection_result = DetectionResult.objects.get(job=job)
    except DetectionResult.DoesNotExist:
        detection_result = None
    
    context = {
        'job': job,
        'detection_result': detection_result,
    }
    return render(request, 'change_detection/results.html', context)

@login_required
def history_view(request):
    jobs = ChangeDetectionJob.objects.filter(user=request.user).order_by('-created_at')
    return render(request, 'change_detection/history.html', {'jobs': jobs})

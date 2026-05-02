from django.shortcuts import render, redirect
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from .models import Dataset
import os
import zipfile
import shutil
from django.conf import settings

@login_required
def dataset_upload_view(request):
    if request.method == 'POST':
        name = request.POST.get('name')
        dataset_type = request.POST.get('dataset_type')
        description = request.POST.get('description')
        dataset_zip = request.FILES.get('dataset_zip')

        if not all([name, dataset_type, description, dataset_zip]):
            messages.error(request, 'All fields are required')
            return redirect('datasets:upload')

        # Create dataset directory
        dataset_dir = os.path.join(settings.MEDIA_ROOT, 'datasets', name.replace(' ', '_'))
        os.makedirs(dataset_dir, exist_ok=True)

        # Extract zip file
        try:
            with zipfile.ZipFile(dataset_zip, 'r') as zip_ref:
                zip_ref.extractall(dataset_dir)

            # Check for required directories
            a_path = os.path.join(dataset_dir, 'A')
            b_path = os.path.join(dataset_dir, 'B')
            label_path = os.path.join(dataset_dir, 'label')

            if not all(os.path.exists(p) for p in [a_path, b_path, label_path]):
                shutil.rmtree(dataset_dir)
                messages.error(request, 'Dataset must contain A/, B/, and label/ directories')
                return redirect('datasets:upload')

            # Count images
            image_count = len([f for f in os.listdir(a_path) if f.endswith(('.png', '.jpg', '.jpeg'))])

            # Create dataset record
            dataset = Dataset.objects.create(
                name=name,
                dataset_type=dataset_type,
                description=description,
                path=dataset_dir,
                image_count=image_count
            )

            messages.success(request, f'Dataset "{name}" uploaded successfully with {image_count} image pairs!')
            return redirect('datasets:list')

        except Exception as e:
            if os.path.exists(dataset_dir):
                shutil.rmtree(dataset_dir)
            messages.error(request, f'Error processing dataset: {str(e)}')
            return redirect('datasets:upload')

    return render(request, 'datasets/upload.html')

@login_required
def dataset_list_view(request):
    datasets = Dataset.objects.all().order_by('-created_at')
    return render(request, 'datasets/list.html', {'datasets': datasets})

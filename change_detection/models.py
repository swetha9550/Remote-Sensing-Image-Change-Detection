from django.db import models
from django.contrib.auth.models import User

class ChangeDetectionJob(models.Model):
    STATUS_CHOICES = [
        ('pending', 'Pending'),
        ('processing', 'Processing'),
        ('completed', 'Completed'),
        ('failed', 'Failed'),
    ]
    
    user = models.ForeignKey(User, on_delete=models.CASCADE)
    job_name = models.CharField(max_length=200)
    image_time1 = models.ImageField(upload_to='uploads/time1/')
    image_time2 = models.ImageField(upload_to='uploads/time2/')
    result_image = models.ImageField(upload_to='results/', blank=True, null=True)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default='pending')
    created_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    
    # Preprocessing parameters
    normalized = models.BooleanField(default=True)
    resized = models.BooleanField(default=True)
    noise_filtered = models.BooleanField(default=True)
    
    # Results
    changed_pixels = models.IntegerField(null=True, blank=True)
    unchanged_pixels = models.IntegerField(null=True, blank=True)
    change_percentage = models.FloatField(null=True, blank=True)
    
    def __str__(self):
        return f"{self.job_name} - {self.user.username}"

class DetectionResult(models.Model):
    job = models.OneToOneField(ChangeDetectionJob, on_delete=models.CASCADE)
    precision = models.FloatField(null=True, blank=True)
    recall = models.FloatField(null=True, blank=True)
    f1_score = models.FloatField(null=True, blank=True)
    iou = models.FloatField(null=True, blank=True)
    processing_time = models.FloatField(null=True, blank=True)
    
    def __str__(self):
        return f"Results for {self.job.job_name}"

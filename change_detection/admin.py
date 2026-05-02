from django.contrib import admin
from .models import ChangeDetectionJob, DetectionResult

@admin.register(ChangeDetectionJob)
class ChangeDetectionJobAdmin(admin.ModelAdmin):
    list_display = ['job_name', 'user', 'status', 'change_percentage', 'created_at']
    list_filter = ['status', 'created_at']
    search_fields = ['job_name', 'user__username']
    readonly_fields = ['created_at', 'completed_at']

@admin.register(DetectionResult)
class DetectionResultAdmin(admin.ModelAdmin):
    list_display = ['job', 'precision', 'recall', 'f1_score', 'iou']
    search_fields = ['job__job_name']

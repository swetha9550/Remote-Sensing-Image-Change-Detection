from django.contrib import admin
from .models import Dataset, ModelConfiguration, TrainingLog

@admin.register(Dataset)
class DatasetAdmin(admin.ModelAdmin):
    list_display = ['name', 'dataset_type', 'image_count', 'is_active', 'created_at']
    list_filter = ['dataset_type', 'is_active', 'created_at']
    search_fields = ['name', 'description']

@admin.register(ModelConfiguration)
class ModelConfigurationAdmin(admin.ModelAdmin):
    list_display = ['name', 'model_type', 'learning_rate', 'batch_size', 'epochs', 'is_active']
    list_filter = ['model_type', 'is_active']
    search_fields = ['name']

@admin.register(TrainingLog)
class TrainingLogAdmin(admin.ModelAdmin):
    list_display = ['configuration', 'dataset', 'epoch', 'train_loss', 'f1_score', 'timestamp']
    list_filter = ['configuration', 'dataset', 'timestamp']
    readonly_fields = ['timestamp']

from django.contrib import admin
from .models import SystemLog

@admin.register(SystemLog)
class SystemLogAdmin(admin.ModelAdmin):
    list_display = ['log_type', 'module', 'message', 'timestamp']
    list_filter = ['log_type', 'module', 'timestamp']
    search_fields = ['message', 'module']
    readonly_fields = ['timestamp']

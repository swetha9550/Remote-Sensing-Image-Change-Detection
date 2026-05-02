from django.db import models

class Dataset(models.Model):
    DATASET_TYPES = [
        ('CLCD', 'CLCD'),
        ('PX-CLCD', 'PX-CLCD'),
        ('LEVIR-CD', 'LEVIR-CD'),
        ('S2Looking', 'S2Looking'),
    ]
    
    name = models.CharField(max_length=100)
    dataset_type = models.CharField(max_length=20, choices=DATASET_TYPES)
    description = models.TextField()
    path = models.CharField(max_length=500)
    image_count = models.IntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)
    is_active = models.BooleanField(default=True)
    
    def __str__(self):
        return f"{self.name} ({self.dataset_type})"

class ModelConfiguration(models.Model):
    name = models.CharField(max_length=100)
    model_type = models.CharField(max_length=50, default='LENet')
    learning_rate = models.FloatField(default=0.001)
    batch_size = models.IntegerField(default=16)
    epochs = models.IntegerField(default=100)
    csdw_enabled = models.BooleanField(default=True)
    layer_exchange_enabled = models.BooleanField(default=True)
    weights_path = models.CharField(max_length=500, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    is_active = models.BooleanField(default=False)
    
    # Real-time training fields
    is_training = models.BooleanField(default=False)
    current_epoch = models.IntegerField(default=0)
    current_train_loss = models.FloatField(null=True, blank=True)
    current_val_loss = models.FloatField(null=True, blank=True)
    current_f1 = models.FloatField(null=True, blank=True)
    training_started_at = models.DateTimeField(null=True, blank=True)
    
    def __str__(self):
        return self.name

class TrainingLog(models.Model):
    configuration = models.ForeignKey(ModelConfiguration, on_delete=models.CASCADE)
    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE)
    epoch = models.IntegerField()
    train_loss = models.FloatField()
    val_loss = models.FloatField(null=True, blank=True)
    precision = models.FloatField(null=True, blank=True)
    recall = models.FloatField(null=True, blank=True)
    f1_score = models.FloatField(null=True, blank=True)
    iou = models.FloatField(null=True, blank=True)
    timestamp = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"{self.configuration.name} - Epoch {self.epoch}"

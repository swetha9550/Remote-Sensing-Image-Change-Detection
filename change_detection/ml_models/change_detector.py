import torch
import numpy as np
import cv2
import os
from .lenet_model import LENet
from .preprocessing import ImagePreprocessor

# Try to import LENetLite
try:
    from .lenet_lite import LENetLite
    LITE_AVAILABLE = True
except ImportError:
    LITE_AVAILABLE = False

class ChangeDetector:
    def __init__(self, model_path=None, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.preprocessor = ImagePreprocessor()
        self.model = None
        
        # Auto-load model if no path provided
        if model_path is None:
            model_path = self.find_best_model()
        
        if model_path and os.path.exists(model_path):
            self.load_model_smart(model_path)
        else:
            print("⚠ Warning: No trained model found. Using LENet with random initialization.")
            self.model = LENet(in_channels=3, num_classes=2).to(self.device)
        
        if self.model is None:
            self.model = LENet(in_channels=3, num_classes=2).to(self.device)
        
        self.model.eval()
    
    def find_best_model(self):
        """Automatically find the best trained model"""
        weights_dir = 'trained_models/weights'
        
        if not os.path.exists(weights_dir):
            return None
        
        import glob
        model_patterns = [
            'lenet_lite_fast.pth',
            '*_best.pth',
            '*_final.pth',
            '*.pth'
        ]
        
        for pattern in model_patterns:
            models = glob.glob(os.path.join(weights_dir, pattern))
            if models:
                latest_model = max(models, key=os.path.getmtime)
                print(f"✓ Found model: {latest_model}")
                return latest_model
        
        return None
    
    def load_model_smart(self, path):
        """Smart model loader - tries both LENet and LENetLite"""
        try:
            state_dict = torch.load(path, map_location=self.device)
            
            # Check model size to determine which architecture
            first_layer_key = 'encoder1.0.weight'
            if first_layer_key in state_dict:
                first_layer_shape = state_dict[first_layer_key].shape
                
                # LENetLite has 32 channels, LENet has 64
                if first_layer_shape[0] == 32:
                    print("✓ Detected LENetLite model")
                    if LITE_AVAILABLE:
                        self.model = LENetLite(in_channels=3, num_classes=2).to(self.device)
                    else:
                        print("✗ LENetLite not available, creating it now...")
                        # We'll use LENet with random init
                        self.model = LENet(in_channels=3, num_classes=2).to(self.device)
                        print("⚠ Using LENet with random weights instead")
                        return
                elif first_layer_shape[0] == 64:
                    print("✓ Detected LENet (full) model")
                    self.model = LENet(in_channels=3, num_classes=2).to(self.device)
                else:
                    print(f"⚠ Unknown model architecture (channels: {first_layer_shape[0]})")
                    self.model = LENet(in_channels=3, num_classes=2).to(self.device)
                    return
                
                # Load the weights
                self.model.load_state_dict(state_dict)
                print(f"✓ Model loaded successfully from {path}")
            else:
                print("✗ Invalid model file")
                self.model = LENet(in_channels=3, num_classes=2).to(self.device)
                
        except Exception as e:
            print(f"✗ Error loading model: {e}")
            print("  Using LENet with random initialization")
            self.model = LENet(in_channels=3, num_classes=2).to(self.device)
    
    def detect_changes(self, image1_path, image2_path):
        """Perform change detection on bitemporal images"""
        # Preprocess images
        img1 = self.preprocessor.preprocess(image1_path)
        img2 = self.preprocessor.preprocess(image2_path)
        
        # Store original size
        original_size = img1.shape[:2]
        
        # Align images
        img1, img2 = self.preprocessor.align_images(img1, img2)
        
        # Convert to tensors
        img1_tensor = torch.from_numpy(img1).permute(2, 0, 1).unsqueeze(0).to(self.device)
        img2_tensor = torch.from_numpy(img2).permute(2, 0, 1).unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            output = self.model(img1_tensor, img2_tensor)
            pred = torch.argmax(output, dim=1).squeeze().cpu().numpy()
        
        # Resize prediction back to original size if needed
        if pred.shape != original_size:
            pred = cv2.resize(pred.astype(np.uint8), 
                            (original_size[1], original_size[0]), 
                            interpolation=cv2.INTER_NEAREST)
        
        # Calculate statistics
        changed_pixels = np.sum(pred == 1)
        unchanged_pixels = np.sum(pred == 0)
        total_pixels = pred.size
        change_percentage = (changed_pixels / total_pixels) * 100
        
        # Create visualization
        change_map = self.create_change_map(pred, img1)
        
        return {
            'change_map': change_map,
            'changed_pixels': int(changed_pixels),
            'unchanged_pixels': int(unchanged_pixels),
            'change_percentage': float(change_percentage),
            'prediction': pred
        }
    
    def create_change_map(self, prediction, original_image):
        """Create colored change map visualization"""
        # Create RGB change map
        change_map = np.zeros((*prediction.shape, 3), dtype=np.uint8)
        
        # Unchanged areas in green
        change_map[prediction == 0] = [0, 255, 0]
        
        # Changed areas in red
        change_map[prediction == 1] = [255, 0, 0]
        
        # Blend with original image
        original_uint8 = (original_image * 255).astype(np.uint8)
        
        # Resize if needed
        if change_map.shape[:2] != original_uint8.shape[:2]:
            change_map = cv2.resize(change_map, 
                                   (original_uint8.shape[1], original_uint8.shape[0]))
        
        blended = cv2.addWeighted(original_uint8, 0.6, change_map, 0.4, 0)
        
        return blended

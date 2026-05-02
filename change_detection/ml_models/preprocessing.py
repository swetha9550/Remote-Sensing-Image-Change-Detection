import cv2
import numpy as np
from PIL import Image

class ImagePreprocessor:
    def __init__(self, target_size=(256, 256)):
        self.target_size = target_size
    
    def normalize(self, image):
        """Normalize image to [0, 1] range"""
        return image.astype(np.float32) / 255.0
    
    def resize(self, image):
        """Resize image to target size"""
        return cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)
    
    def denoise(self, image):
        """Apply Gaussian blur for noise reduction"""
        return cv2.GaussianBlur(image, (5, 5), 0)
    
    def preprocess(self, image_path):
        """Complete preprocessing pipeline"""
        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image from {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply preprocessing steps
        image = self.resize(image)
        image = self.denoise(image)
        image = self.normalize(image)
        
        return image
    
    def align_images(self, img1, img2):
        """Ensure spatial alignment of bitemporal images"""
        # Simple alignment check
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]))
        return img1, img2

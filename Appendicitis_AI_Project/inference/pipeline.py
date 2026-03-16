"""
Standalone Inference Pipeline

This module decouples the ML inference from web frontend.
It handles the complete workflow: preprocessing → feature extraction → classification.
"""

import os
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
from pathlib import Path
import sys

# Add parent directory for model imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from classifier.model import AppendicitisCNN
from utils.config import Config


class InferencePipeline:
    """
    Complete inference pipeline for appendicitis detection.
    
    This class encapsulates all ML logic and is completely independent
    of web frameworks. It can be used in any context (CLI, batch processing, etc.)
    """
    
    def __init__(self, model_path=None, device=None):
        """
        Initialize the inference pipeline.
        
        Args:
            model_path: Path to trained model. If None, uses default from config.
            device: 'cuda' or 'cpu'. Auto-detects if None.
        """
        self.device = device or Config.DEVICE
        self.model_path = model_path or Config.MODEL_SAVE_PATH
        
        # Ensure model directory exists
        model_dir = Path(self.model_path).parent
        if not model_dir.exists():
            model_dir.mkdir(parents=True, exist_ok=True)
        
        # Load model if available
        self.model = self._load_model()
        
        # Define preprocessing transforms (matching training pipeline)
        self.transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize((Config.IMAGE_SIZE, Config.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        
        # Feature extraction functions (for explainability)
        self.feature_extractors = {
            'mean_intensity': self._extract_mean_intensity,
            'std_intensity': self._extract_std_intensity,
            'edge_density': self._extract_edge_density,
            'laplacian_variance': self._extract_laplacian_variance,
            'contrast': self._extract_contrast,
            'texture_energy': self._extract_texture_energy
        }
    
    def _load_model(self):
        """
        Load the trained CNN model.
        Returns None if model file doesn't exist (for fallback mode).
        """
        if not os.path.exists(self.model_path):
            print(f"Warning: Model not found at {self.model_path}")
            print("System will use rule-based fallback inference.")
            return None
        
        try:
            model = AppendicitisCNN(num_classes=2)
            model.load_state_dict(torch.load(self.model_path, map_location=self.device))
            model.to(self.device)
            model.eval()
            print(f"✓ Model loaded successfully from {self.model_path}")
            return model
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Falling back to rule-based inference.")
            return None
    
    def preprocess_image(self, image_path):
        """
        Preprocess CT image for model input.
        
        Args:
            image_path: Path to CT image (PNG, JPG, DICOM, NIFTI)
            
        Returns:
            Preprocessed image tensor and original image array
        """
        # Load image
        if isinstance(image_path, str):
            img = Image.open(image_path).convert('L')
        else:
            img = image_path.convert('L')
        
        # Convert to numpy for feature extraction
        img_array = np.array(img)
        
        # Apply transform for model input
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)
        
        return img_tensor, img_array
    
    def predict(self, image_path):
        """
        Main prediction function.
        
        Args:
            image_path: Path to CT image
            
        Returns:
            Dictionary with:
                - diagnosis: "Normal" or "Appendicitis"
                - probability: Confidence score [0, 1]
                - class_index: 0 (Normal) or 1 (Appendicitis)
                - raw_features: Extracted image features
        """
        # Preprocess
        img_tensor, img_array = self.preprocess_image(image_path)
        
        # Extract features for explainability
        raw_features = self._extract_all_features(img_array)
        
        # Model prediction
        if self.model is not None:
            with torch.no_grad():
                outputs = self.model(img_tensor)
                probabilities = F.softmax(outputs, dim=1)
                probability, predicted = torch.max(probabilities, 1)
                
                prob_normal = probabilities[0][0].item()
                prob_appendicitis = probabilities[0][1].item()
                confidence = probability.item()
                class_idx = predicted.item()
        else:
            # Fallback: rule-based prediction using features
            prob_appendicitis = self._rule_based_probability(raw_features)
            prob_normal = 1.0 - prob_appendicitis
            confidence = max(prob_normal, prob_appendicitis)
            class_idx = 1 if prob_appendicitis > 0.5 else 0
        
        diagnosis = Config.CLASS_NAMES[class_idx]
        
        return {
            'diagnosis': diagnosis,
            'probability': prob_appendicitis if class_idx == 1 else prob_normal,
            'class_index': class_idx,
            'prob_normal': prob_normal,
            'prob_appendicitis': prob_appendicitis,
            'confidence': confidence,
            'raw_features': raw_features
        }
    
    def _extract_all_features(self, img_array):
        """Extract all features for explainability analysis."""
        features = {}
        for name, extractor in self.feature_extractors.items():
            try:
                features[name] = extractor(img_array)
            except Exception as e:
                print(f"Warning: Could not extract {name}: {e}")
                features[name] = 0.0
        return features
    
    def _extract_mean_intensity(self, img_array):
        """Extract mean pixel intensity."""
        return float(np.mean(img_array))
    
    def _extract_std_intensity(self, img_array):
        """Extract standard deviation of pixel intensity."""
        return float(np.std(img_array))
    
    def _extract_edge_density(self, img_array):
        """Extract edge density using Canny edge detection."""
        edges = cv2.Canny(img_array.astype(np.uint8), 50, 150)
        return float(np.mean(edges))
    
    def _extract_laplacian_variance(self, img_array):
        """Extract Laplacian variance (texture measure)."""
        laplacian = cv2.Laplacian(img_array.astype(np.float32), cv2.CV_32F)
        return float(np.abs(laplacian).mean())
    
    def _extract_contrast(self, img_array):
        """Extract image contrast."""
        return float(np.max(img_array) - np.min(img_array))
    
    def _extract_texture_energy(self, img_array):
        """Extract texture energy using local variance."""
        kernel = np.ones((3, 3)) / 9
        local_mean = cv2.filter2D(img_array.astype(np.float32), -1, kernel)
        local_var = np.mean((img_array.astype(np.float32) - local_mean) ** 2)
        return float(local_var)
    
    def _rule_based_probability(self, features):
        """
        Fallback rule-based probability estimation.
        Used when model is not available.
        """
        risk_score = 0.0
        
        # Mean intensity (lower = higher appendicitis risk)
        mean_int = features.get('mean_intensity', 80)
        if mean_int < 60:
            risk_score += 0.4
        elif mean_int < 70:
            risk_score += 0.3
        elif mean_int < 80:
            risk_score += 0.1
        
        # Laplacian variance (lower = higher risk)
        laplacian = features.get('laplacian_variance', 4.0)
        if laplacian < 3.5:
            risk_score += 0.3
        elif laplacian < 4.0:
            risk_score += 0.2
        
        # Standard deviation (higher = higher risk)
        std_int = features.get('std_intensity', 50)
        if std_int > 58:
            risk_score += 0.1
        
        # Normalize to probability [0, 1]
        probability = min(risk_score, 1.0)
        return probability

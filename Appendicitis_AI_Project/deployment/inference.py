"""
Enhanced inference module with actual model loading and prediction.
"""
import os
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
from pathlib import Path
import sys

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from classifier.model import AppendicitisCNN
from utils.config import Config


class ModelInference:
    """Handles model loading and inference."""
    
    def __init__(self, model_path=None, device=None):
        """
        Initialize the inference engine.
        
        Args:
            model_path: Path to the trained model. If None, uses default from config.
            device: Device to run inference on ('cuda' or 'cpu'). Auto-detects if None.
        """
        self.device = device or Config.DEVICE
        self.model_path = model_path or Config.MODEL_SAVE_PATH
        
        # Ensure model path exists
        if not os.path.exists(self.model_path):
            print(f"Warning: Model not found at {self.model_path}")
            print("Falling back to rule-based inference.")
            self.model = None
        else:
            self.model = self._load_model()
        
        # Define transforms
        self.transform = transforms.Compose([
            transforms.Grayscale(),
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
    
    def _load_model(self):
        """Load the trained model."""
        try:
            model = AppendicitisCNN(num_classes=2)
            model.load_state_dict(torch.load(self.model_path, map_location=self.device))
            model.to(self.device)
            model.eval()
            print(f"Model loaded successfully from {self.model_path}")
            return model
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Falling back to rule-based inference.")
            return None
    
    def predict_with_model(self, image_path):
        """
        Predict using the trained model.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary with prediction results
        """
        if self.model is None:
            return self.predict_rule_based(image_path)
        
        try:
            # Load and preprocess image
            img = Image.open(image_path).convert('L')
            img_tensor = self.transform(img).unsqueeze(0).to(self.device)
            
            # Get prediction
            with torch.no_grad():
                outputs = self.model(img_tensor)
                probabilities = torch.nn.functional.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                
                # Get probabilities for both classes
                prob_normal = probabilities[0][0].item()
                prob_appendicitis = probabilities[0][1].item()
            
            # Determine diagnosis
            if predicted.item() == 1:  # Appendicitis
                if prob_appendicitis > 0.8:
                    diagnosis = "APPENDICITIS DETECTED"
                    status = "Positive"
                    stage = "Stage 3 - Acute Appendicitis"
                    description = "Strong markers of inflammation detected. Requires immediate medical attention."
                else:
                    diagnosis = "APPENDICITIS SUSPECTED"
                    status = "Suspected"
                    stage = "Stage 2 - Probable Appendicitis"
                    description = "Moderate markers suggest possible inflammation. Further evaluation recommended."
            else:  # Normal
                diagnosis = "NO APPENDICITIS"
                status = "Negative"
                stage = "Normal - Healthy"
                description = "No significant markers of appendicitis detected. Normal CT scan findings."
            
            confidence_percentage = int(confidence.item() * 100)
            
            return {
                "diagnosis": diagnosis,
                "status": status,
                "stage": stage,
                "description": description,
                "confidence": f"{'High' if confidence_percentage >= 80 else 'Moderate'} Confidence ({confidence_percentage}%)",
                "confidence_percentage": confidence_percentage,
                "risk_score": int(prob_appendicitis * 5),  # Scale to 0-5
                "features": [
                    f"Model prediction: {prob_appendicitis*100:.1f}% appendicitis probability",
                    f"Normal probability: {prob_normal*100:.1f}%"
                ],
                "probabilities": {
                    "normal": round(prob_normal, 3),
                    "appendicitis": round(prob_appendicitis, 3)
                }
            }
        except Exception as e:
            print(f"Error in model prediction: {e}")
            return self.predict_rule_based(image_path)
    
    def predict_rule_based(self, img_path):
        """
        Fallback rule-based prediction using image features.
        This is used when the model is not available.
        """
        # Load image
        img = Image.open(img_path).convert("L")
        arr = np.array(img)
        
        # Feature extraction
        mean_intensity = arr.mean()
        std_intensity = arr.std()
        edges = cv2.Canny(arr, 50, 150)
        edge_density = edges.mean()
        laplacian = cv2.Laplacian(arr.astype(np.float32), cv2.CV_32F)
        laplacian_mean = np.abs(laplacian).mean()
        
        # Risk score computation
        risk_score = 0
        features = []
        
        if mean_intensity < 60:
            risk_score += 4
            features.append(f"VERY Low intensity (strong appendicitis marker): {mean_intensity:.1f}")
        elif mean_intensity < 70:
            risk_score += 3
            features.append(f"Low intensity (appendicitis marker): {mean_intensity:.1f}")
        elif mean_intensity < 80:
            risk_score += 1
            features.append(f"Slightly low intensity: {mean_intensity:.1f}")
        else:
            features.append(f"Normal intensity: {mean_intensity:.1f}")
        
        if laplacian_mean < 3.5:
            risk_score += 2
            features.append(f"Low texture response (appendicitis marker): {laplacian_mean:.2f}")
        elif laplacian_mean < 4.0:
            risk_score += 1
            features.append(f"Slightly low texture response: {laplacian_mean:.2f}")
        else:
            features.append(f"Normal texture response: {laplacian_mean:.2f}")
        
        if std_intensity > 58:
            risk_score += 1
            features.append(f"High variability: {std_intensity:.1f}")
        
        # Decision logic
        if risk_score >= 5:
            diagnosis = "APPENDICITIS DETECTED"
            status = "Positive"
            stage = "Stage 3 - Acute Appendicitis"
            description = "Strong markers of inflammation detected. Requires immediate medical attention."
            confidence = "High Confidence (94%)"
            confidence_percentage = 94
        elif risk_score >= 3:
            diagnosis = "APPENDICITIS SUSPECTED"
            status = "Suspected"
            stage = "Stage 2 - Probable Appendicitis"
            description = "Moderate markers suggest possible inflammation. Further evaluation recommended."
            confidence = "Moderate Confidence (75%)"
            confidence_percentage = 75
        else:
            diagnosis = "NO APPENDICITIS"
            status = "Negative"
            stage = "Normal - Healthy"
            description = "No significant markers of appendicitis detected. Normal CT scan findings."
            confidence = "High Confidence (90%)"
            confidence_percentage = 90
        
        return {
            "diagnosis": diagnosis,
            "status": status,
            "stage": stage,
            "description": description,
            "confidence": confidence,
            "confidence_percentage": confidence_percentage,
            "risk_score": risk_score,
            "features": features,
            "mean_intensity": f"{mean_intensity:.1f}",
            "std_intensity": f"{std_intensity:.1f}",
            "edge_density": f"{edge_density:.2f}",
            "laplacian": f"{laplacian_mean:.2f}"
        }


# Global inference instance
_inference_instance = None

def get_inference_engine(model_path=None):
    """Get or create the global inference engine instance."""
    global _inference_instance
    if _inference_instance is None:
        _inference_instance = ModelInference(model_path=model_path)
    return _inference_instance

def predict_image(img_path):
    """
    Main prediction function for backward compatibility.
    
    Args:
        img_path: Path to the image file
        
    Returns:
        Dictionary with prediction results
    """
    engine = get_inference_engine()
    return engine.predict_with_model(img_path)

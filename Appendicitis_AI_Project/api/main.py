import io
import base64
from pathlib import Path
from typing import Tuple

import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from classifier.resnet_model import AppendicitisResNet50
from explainability.grad_cam import GradCAM


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_WEIGHTS_PATH = PROJECT_ROOT / "models" / "best_resnet50_cgan.pt"


class PredictionResponse(BaseModel):
    label: str
    probability: float
    gradcam_image: str  # base64 PNG


def build_preprocess_transform() -> transforms.Compose:
    """
    Preprocessing used at training time:
    - Resize to 224x224
    - Convert to tensor
    - Normalize with ImageNet mean/std
    """
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    return transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
        ]
    )


def load_model_and_cam() -> Tuple[torch.nn.Module, GradCAM]:
    """Load the trained classifier and Grad-CAM wrapper."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AppendicitisResNet50(num_classes=1)
    if MODEL_WEIGHTS_PATH.is_file():
        state_dict = torch.load(MODEL_WEIGHTS_PATH, map_location=device)
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Target last convolutional block for Grad-CAM
    target_layer = model.backbone.layer4[-1]
    grad_cam = GradCAM(model=model, target_layer=target_layer)
    return model, grad_cam


app = FastAPI(
    title="Automated Detection of Acute Appendicitis API",
    description="CT-based binary classifier with cGAN-based augmentation and Grad-CAM explainability.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model, _grad_cam = load_model_and_cam()
_transform = build_preprocess_transform()


def _overlay_gradcam_on_image(
    original_pil: Image.Image, cam: np.ndarray
) -> Image.Image:
    """
    Overlay a Grad-CAM heatmap on the original RGB image.
    """
    original_resized = original_pil.resize((224, 224)).convert("RGB")
    img_np = np.array(original_resized)

    heatmap = (cam * 255).astype(np.uint8)
    heatmap = Image.fromarray(heatmap).resize(
        (img_np.shape[1], img_np.shape[0])
    )
    heatmap_np = np.array(heatmap)

    heatmap_color = np.zeros_like(img_np)
    # Simple red heatmap
    heatmap_color[..., 0] = heatmap_np

    overlay = (0.5 * img_np + 0.5 * heatmap_color).astype(np.uint8)
    return Image.fromarray(overlay)


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    """
    Predict Normal vs Acute Appendicitis from a contrast-enhanced CT slice.
    Returns:
    - Prediction label
    - Probability (of appendicitis)
    - Grad-CAM heatmap overlay as base64-encoded PNG
    """
    contents = await file.read()
    pil_image = Image.open(io.BytesIO(contents)).convert("RGB")

    tensor = _transform(pil_image).unsqueeze(0)
    device = next(_model.parameters()).device
    tensor = tensor.to(device)

    with torch.no_grad():
        logits = _model(tensor)
        prob = torch.sigmoid(logits).item()

    label = "Acute Appendicitis" if prob >= 0.5 else "Normal"

    # Grad-CAM (requires gradient, so re-run with grad)
    tensor.requires_grad_(True)
    _model.zero_grad()
    logits = _model(tensor)
    # We treat logit as probability for positive class for Grad-CAM
    score = logits.view(-1)[0]
    score.backward()

    cam = _grad_cam.generate_cam(tensor)
    overlay = _overlay_gradcam_on_image(pil_image, cam)

    buf = io.BytesIO()
    overlay.save(buf, format="PNG")
    buf.seek(0)
    gradcam_b64 = base64.b64encode(buf.read()).decode("utf-8")

    return PredictionResponse(
        label=label,
        probability=float(prob),
        gradcam_image=gradcam_b64,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )


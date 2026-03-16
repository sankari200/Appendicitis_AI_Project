import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms

from classifier.model import AppendicitisCNN
from explainability.grad_cam import GradCAM


# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AppendicitisCNN(num_classes=2).to(device)
model.load_state_dict(torch.load("../classifier/appendicitis_cnn.pth", map_location=device))
model.eval()

# Target layer (last conv layer)
target_layer = model.conv3
cam_generator = GradCAM(model, target_layer)

# Image preprocessing
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

def visualize(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    img_resized = cv2.resize(img, (128, 128))
    input_tensor = transform(img).unsqueeze(0).to(device)

    cam = cam_generator.generate_cam(input_tensor)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    overlay = heatmap * 0.4 + np.stack([img_resized]*3, axis=-1)

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 3, 1)
    plt.title("Original CT")
    plt.imshow(img_resized, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Grad-CAM")
    plt.imshow(heatmap)
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Overlay")
    plt.imshow(overlay.astype(np.uint8))
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    test_image = "../dataset/processed/test/appendicitis/sample.png"
    visualize(test_image)

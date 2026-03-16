import torch
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score

from model import AppendicitisCNN


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])


from utils.config import Config

def evaluate_model(model_path=None, test_path="../dataset/processed/test/"):
    """Evaluate the trained CNN on the test dataset.

    Defaults use values from :class:`Config` so that the function works
    regardless of the current working directory.
    """
    if model_path is None:
        model_path = Config.MODEL_SAVE_PATH

    test_data = ImageFolder(test_path, transform=transform)
    test_loader = DataLoader(test_data, batch_size=32, shuffle=False)

    model = AppendicitisCNN(num_classes=2).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.numpy())
            y_pred.extend(preds.cpu().numpy())

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred,
            target_names=["Normal", "Appendicitis"],
            output_dict=True
        )
    }


if __name__ == "__main__":
    metrics = evaluate_model()
    print("Classification Report:")
    print(metrics["classification_report"])
    print("Confusion Matrix:")
    print(metrics["confusion_matrix"])

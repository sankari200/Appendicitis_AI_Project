import torch

class Config:
    # Paths
    TRAIN_DIR = "../dataset/processed/train/"
    VAL_DIR = "../dataset/processed/val/"
    TEST_DIR = "../dataset/processed/test/"
    MODEL_SAVE_PATH = "../classifier/appendicitis_cnn.pth"
    LOG_DIR = "../outputs/logs/"

    # Image settings
    IMAGE_SIZE = 128
    CHANNELS = 1

    # Training parameters
    BATCH_SIZE = 32
    EPOCHS = 20
    LEARNING_RATE = 1e-4

    # Device
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Classes
    CLASS_NAMES = ["Normal", "Appendicitis"]

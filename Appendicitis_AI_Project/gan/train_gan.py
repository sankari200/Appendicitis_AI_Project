import os
import yaml
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from generator import Generator
from discriminator import Discriminator


# Load config
with open("gan_config.yaml", "r") as f:
    config = yaml.safe_load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Data
transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize(config["image_size"]),
    transforms.CenterCrop(config["image_size"]),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

dataset = ImageFolder(config["train_data_path"], transform=transform)
loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True)

# Models
G = Generator(config["latent_dim"], config["channels"]).to(device)
D = Discriminator(config["channels"]).to(device)

criterion = nn.BCELoss()
optimizer_G = torch.optim.Adam(G.parameters(), lr=config["learning_rate"], betas=(config["beta1"], 0.999))
optimizer_D = torch.optim.Adam(D.parameters(), lr=config["learning_rate"], betas=(config["beta1"], 0.999))

# Training
for epoch in range(config["epochs"]):
    for i, (real_images, _) in enumerate(loader):

        real_images = real_images.to(device)
        batch_size = real_images.size(0)

        real_labels = torch.ones(batch_size, device=device)
        fake_labels = torch.zeros(batch_size, device=device)

        # Train Discriminator
        z = torch.randn(batch_size, config["latent_dim"], 1, 1, device=device)
        fake_images = G(z)

        D_real = criterion(D(real_images), real_labels)
        D_fake = criterion(D(fake_images.detach()), fake_labels)
        D_loss = D_real + D_fake

        optimizer_D.zero_grad()
        D_loss.backward()
        optimizer_D.step()

        # Train Generator
        G_loss = criterion(D(fake_images), real_labels)

        optimizer_G.zero_grad()
        G_loss.backward()
        optimizer_G.step()

    print(f"Epoch [{epoch+1}/{config['epochs']}], D Loss: {D_loss.item():.4f}, G Loss: {G_loss.item():.4f}")

torch.save(G.state_dict(), "generator.pth")
print("[SUCCESS] GAN training completed.")

import os
import yaml
import torch
from torchvision.utils import save_image
from generator import Generator


with open("gan_config.yaml", "r") as f:
    config = yaml.safe_load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(config["generated_output_path"], exist_ok=True)

G = Generator(config["latent_dim"], config["channels"]).to(device)
G.load_state_dict(torch.load("generator.pth", map_location=device))
G.eval()

num_samples = 500

for i in range(num_samples):
    z = torch.randn(1, config["latent_dim"], 1, 1, device=device)
    fake_image = G(z)
    save_image(fake_image, f"{config['generated_output_path']}/gan_{i}.png", normalize=True)

print(f"[SUCCESS] {num_samples} synthetic CT images generated.")

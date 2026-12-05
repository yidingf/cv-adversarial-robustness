
import torch
from adapters import adversarial

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading adversarially trained ResNet-18...")

model = adversarial()

model = model.to(device).eval()

print("Model loaded successfully!")
print("Device:", device)

x = torch.rand(2, 3, 32, 32, device=device)

with torch.no_grad():
    output = model(x)

print("Output shape:", output.shape)

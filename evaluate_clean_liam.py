
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from adapters import adversarial
from pathlib import Path

device = "cuda" if torch.cuda.is_available() else "cpu"

model = adversarial().to(device).eval()

# Load CIFAR-10 test data
test_dataset = datasets.CIFAR10(
    root=str(Path(__file__).resolve().parent.parent / "data"),
    train=False,
    download=True,
    transform=transforms.ToTensor()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=0
)

correct = 0
total = 0

print("Evaluating clean accuracy...")

with torch.inference_mode():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = 100.0 * correct / total

print("Model: Addepalli2021Towards_RN18")
print(f"Total images: {total}")
print(f"Correct predictions: {correct}")
print(f"Clean Accuracy: {accuracy:.2f}%")

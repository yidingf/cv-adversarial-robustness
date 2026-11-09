"""Team members add factories here; all models accept raw [0,1] BCHW RGB.
Factories return an eval-mode nn.Module producing ten logits, never softmax.
Normalization belongs inside the returned module, exactly once.
"""
import torch
from torch import nn

class Normalize(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))
    def forward(self, x):
        return self.model((x - self.mean) / self.std)

def toy():
    """Random linear model ONLY for software checks; not a trained baseline."""
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 10))

# Example (replace architecture and checkpoint with the owner's actual choices):
# def standard():
#     model = build_actual_cifar_resnet18()
#     model.load_state_dict(torch.load('checkpoint.pt', map_location='cpu', weights_only=True))
#     return Normalize(model, ACTUAL_TRAINING_MEAN, ACTUAL_TRAINING_STD)
# RobustBench models may already normalize internally: inspect before wrapping.

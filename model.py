import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class BrainTumorCNN(nn.Module):

    def __init__(self, num_classes=4):
        super().__init__()

        # Load pretrained ResNet18
        self.backbone = resnet18(
            weights=ResNet18_Weights.DEFAULT
        )

        # Freeze all pretrained layers
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        # Unfreeze the final ResNet18 block
        for parameter in self.backbone.layer4.parameters():
            parameter.requires_grad = True

        # Replace classification layer
        features = self.backbone.fc.in_features

        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


if __name__ == "__main__":

    model = BrainTumorCNN()

    sample = torch.randn(1, 3, 224, 224)

    output = model(sample)

    print("Model output shape:", output.shape)

    print("\nTrainable parameters:")

    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            print(name)
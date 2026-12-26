
from pathlib import Path
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights

# ---------------- CONFIGURATION ----------------

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "MRI_Verification_Dataset"

MODEL_PATH = PROJECT_DIR / "best_mri_verification.pth"

BATCH_SIZE = 16
EPOCHS = 8
LEARNING_RATE = 0.0001

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)

# ---------------- IMAGE TRANSFORMS ----------------

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# ---------------- LOAD DATASETS ----------------

train_dataset = datasets.ImageFolder(
    DATASET_DIR / "train",
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    DATASET_DIR / "val",
    transform=eval_transform
)

print("\nClass mapping:", train_dataset.class_to_idx)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))

if set(train_dataset.classes) != {"mri", "non_mri"}:
    raise ValueError(
        "Expected exactly two folders: mri and non_mri."
    )

if len(train_dataset) == 0 or len(val_dataset) == 0:
    raise ValueError("Training or validation dataset is empty.")

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# ---------------- BUILD MODEL ----------------

model = models.resnet18(
    weights=ResNet18_Weights.DEFAULT
)

for parameter in model.parameters():
    parameter.requires_grad = False

features = model.fc.in_features

model.fc = nn.Sequential(
    nn.Dropout(0.4),
    nn.Linear(features, 2)
)

model = model.to(DEVICE)

# ---------------- LOSS AND OPTIMIZER ----------------

# Class-weighted loss helps with class imbalance.
counts = torch.bincount(
    torch.tensor(train_dataset.targets),
    minlength=2
).float()

if torch.any(counts == 0):
    raise ValueError("Both classes must contain training images.")

weights = counts.sum() / (2 * counts)
weights = weights.to(DEVICE)

criterion = nn.CrossEntropyLoss(weight=weights)

optimizer = torch.optim.Adam(
    model.fc.parameters(),
    lr=LEARNING_RATE
)

# ---------------- TRAINING ----------------

best_val_accuracy = 0.0
best_state = None

for epoch in range(EPOCHS):

    model.train()
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        predictions = outputs.argmax(dim=1)

        train_correct += (predictions == labels).sum().item()
        train_total += labels.size(0)

    train_accuracy = 100 * train_correct / train_total

    # Validation
    model.eval()
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    val_accuracy = 100 * val_correct / val_total

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Accuracy: {train_accuracy:.2f}% | "
        f"Validation Accuracy: {val_accuracy:.2f}%"
    )

    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        best_state = copy.deepcopy(model.state_dict())

# ---------------- SAVE BEST MODEL ----------------

if best_state is None:
    raise RuntimeError("Training did not produce a model checkpoint.")

torch.save(
    {
        "model_state_dict": best_state,
        "class_to_idx": train_dataset.class_to_idx,
        "best_val_accuracy": best_val_accuracy
    },
    MODEL_PATH
)

print("\nTraining completed!")
print(f"Best validation accuracy: {best_val_accuracy:.2f}%")
print("Model saved at:", MODEL_PATH)


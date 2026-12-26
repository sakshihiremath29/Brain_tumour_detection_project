
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns

from dataset import test_dataset
from model import BrainTumorCNN
from config import CLASSES


# 1. Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)
print("Number of test images:", len(test_dataset))


# 2. Load test dataset
test_loader = DataLoader(
    test_dataset,
    batch_size=16,
    shuffle=False
)


# 3. Load trained model
model = BrainTumorCNN().to(device)

checkpoint = torch.load(
    "best_brain_tumor_cnn.pth",
    map_location=device,
    weights_only=False
)
# Verify class ordering
if checkpoint.get("classes") != CLASSES:
    raise ValueError(
        "Checkpoint class order does not match config.py!"
    )

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Checkpoint class order verified.")


# 4. Generate predictions
actual_labels = []
predicted_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)

        outputs = model(images)
        predictions = torch.argmax(outputs, dim=1)

        actual_labels.extend(labels.numpy())
        predicted_labels.extend(predictions.cpu().numpy())


# 5. Calculate metrics
accuracy = accuracy_score(
    actual_labels,
    predicted_labels
)

print("\n========== TEST RESULTS ==========")
print("Test Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

print(
    classification_report(
        actual_labels,
        predicted_labels,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        zero_division=0
    )
)


# 6. Generate confusion matrix
cm = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=list(range(len(CLASSES)))
)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASSES,
    yticklabels=CLASSES
)

plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")
plt.title("Brain MRI Classification - Confusion Matrix")

plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=300)

print("\nConfusion matrix saved as confusion_matrix.png")

plt.close()

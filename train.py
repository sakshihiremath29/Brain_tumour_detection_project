import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset import train_dataset, val_dataset
from model import BrainTumorCNN
from config import CLASSES, PROJECT_DIR

# Device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_num_threads(4)

# Training settings
BATCH_SIZE = 16
EPOCHS = 10
LEARNING_RATE = 0.0001

print("Training device:", device)
print("Starting improved ResNet18 training...")

# Data loaders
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

# Model
model = BrainTumorCNN().to(device)

# Class weights
counts = torch.tensor([
    train_dataset.labels.count(i)
    for i in range(len(CLASSES))
], dtype=torch.float)

weights = len(train_dataset) / (len(CLASSES) * counts)
weights = weights.to(device)

criterion = nn.CrossEntropyLoss(weight=weights)

# Train layer4 and classification layer
optimizer = optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE
)

best_accuracy = 0.0
save_path = PROJECT_DIR / "best_brain_tumor_cnn.pth"

start_time = time.time()

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    train_accuracy = 100 * correct / total
    train_loss = running_loss / len(train_loader)

    # Validation
    model.eval()

    val_correct = 0
    val_total = 0
    val_loss = 0.0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)
            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    val_accuracy = 100 * val_correct / val_total
    val_loss /= len(val_loader)

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Training Loss: {train_loss:.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        torch.save({
            "model_state_dict": model.state_dict(),
            "classes": CLASSES,
            "validation_accuracy": best_accuracy
        }, save_path)

        print("Best model saved!")

print("\nTraining completed!")
print("Best validation accuracy:", round(best_accuracy, 2), "%")
print("Time taken:", round((time.time() - start_time) / 60, 2), "minutes")
print("Model saved at:", save_path)

import csv
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report

from config import CLASSES, PROJECT_DIR
from dataset import test_dataset
from model import BrainTumorCNN


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    # Load the existing trained model
    checkpoint_path = PROJECT_DIR / "best_brain_tumor_cnn.pth"

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    if checkpoint.get("classes") != CLASSES:
        raise ValueError(
            "Checkpoint class order does not match config.py"
        )

    model = BrainTumorCNN().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    loader = DataLoader(
        test_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    actual_labels = []
    predicted_labels = []
    errors = []

    print("\nChecking all test images...")

    with torch.no_grad():
        for images, labels in loader:

            images = images.to(device)

            outputs = model(images)
            probabilities = F.softmax(outputs, dim=1)

            predictions = probabilities.argmax(dim=1)

            for i in range(len(labels)):
                actual = labels[i].item()
                predicted = predictions[i].item()

                actual_labels.append(actual)
                predicted_labels.append(predicted)

                if actual != predicted:
                    row = {
                        "filename": test_dataset.image_paths[
                            len(actual_labels) - 1
                        ].name,
                        "actual_class": CLASSES[actual],
                        "predicted_class": CLASSES[predicted],
                        "confidence": round(
                            probabilities[i, predicted].item() * 100, 2
                        )
                    }

                    for class_index, class_name in enumerate(CLASSES):
                        row[class_name + "_probability"] = round(
                            probabilities[i, class_index].item() * 100,
                            2
                        )

                    errors.append(row)

    # Overall classification report
    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            actual_labels,
            predicted_labels,
            labels=list(range(len(CLASSES))),
            target_names=CLASSES,
            digits=4,
            zero_division=0
        )
    )

    # Confusion matrix
    matrix = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=list(range(len(CLASSES)))
    )

    print("\n========== CONFUSION MATRIX ==========")
    print("Actual rows | Predicted columns")
    print("Classes:", CLASSES)
    print(matrix)

    # Class-wise error summary
    print("\n========== CLASS-WISE ERROR SUMMARY ==========")

    for index, class_name in enumerate(CLASSES):

        total = actual_labels.count(index)

        correct = sum(
            1 for actual, predicted
            in zip(actual_labels, predicted_labels)
            if actual == index and predicted == index
        )

        incorrect = total - correct

        print(f"\n{class_name.upper()}")
        print("Total images:", total)
        print("Correct predictions:", correct)
        print("Incorrect predictions:", incorrect)

        if incorrect:
            print("Incorrectly predicted as:")

            for predicted_index, predicted_name in enumerate(CLASSES):
                count = matrix[index][predicted_index]

                if predicted_index != index and count > 0:
                    print(f"  {predicted_name}: {count}")

    # Save every misclassified image to CSV
    csv_path = PROJECT_DIR / "misclassified_images.csv"

    if errors:
        with open(
            csv_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=errors[0].keys()
            )

            writer.writeheader()
            writer.writerows(errors)

    print("\n========== FINAL SUMMARY ==========")
    print("Total test images:", len(actual_labels))
    print("Correct predictions:", len(actual_labels) - len(errors))
    print("Incorrect predictions:", len(errors))
    print("Misclassification details saved to:", csv_path)


if __name__ == "__main__":
    main()

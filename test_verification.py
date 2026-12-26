
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


# Project paths
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "best_mri_verification.pth"

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Image preprocessing (same as training evaluation)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# Load trained verification model
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )

    model = models.resnet18(weights=None)

    features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(features, 2)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(DEVICE)
    model.eval()

    class_to_idx = checkpoint["class_to_idx"]

    idx_to_class = {
        index: name
        for name, index in class_to_idx.items()
    }

    return model, idx_to_class


# Predict image type
def predict_image(model, idx_to_class, image_path):

    image_path = Path(image_path.strip().strip('"'))

    if not image_path.is_file():
        print("ERROR: Image file not found.")
        return

    try:
        image = Image.open(image_path).convert("RGB")
        image_tensor = transform(image).unsqueeze(0)
        image_tensor = image_tensor.to(DEVICE)

        with torch.no_grad():
            output = model(image_tensor)
            probabilities = torch.softmax(output, dim=1)[0]

        predicted_index = probabilities.argmax().item()
        predicted_class = idx_to_class[predicted_index]
        confidence = probabilities[predicted_index].item() * 100

        print("\nImage:", image_path.name)
        print("Prediction:", predicted_class.upper())
        print(f"Model confidence: {confidence:.2f}%")

        if predicted_class == "mri":
            print("Result: MRI-like image. It can proceed to tumour analysis.")
        else:
            print("Result: Non-MRI image. It should be rejected.")

    except Exception as error:
        print("ERROR while processing image:", error)


if __name__ == "__main__":

    print("MRI IMAGE VERIFICATION TEST")
    print("---------------------------")

    model, idx_to_class = load_model()

    print("Model loaded successfully!")

    while True:

        image_path = input(
            "\nEnter image path (or type exit): "
        ).strip()

        if image_path.lower() == "exit":
            break

        if not image_path:
            continue

        predict_image(
            model,
            idx_to_class,
            image_path
        )

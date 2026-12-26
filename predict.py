
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from model import BrainTumorCNN
from config import CLASSES
from gradcam import GradCAM, create_gradcam_overlay


device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Same preprocessing used during training
image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def load_model():

    model = BrainTumorCNN().to(device)

    checkpoint_path = "best_brain_tumor_cnn.pth"

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


def predict_image(image):

    model = load_model()

    image = image.convert("RGB")

    image_tensor = image_transforms(
        image
    ).unsqueeze(0).to(device)

    # Generate prediction
    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = F.softmax(
            outputs, dim=1
        )

        confidence, predicted_index = torch.max(
            probabilities, dim=1
        )

    predicted_class = CLASSES[
        predicted_index.item()
    ]

    confidence_score = confidence.item() * 100

    # Generate Grad-CAM
    gradcam = GradCAM(
        model,
        model.backbone.layer4[-1]
    )

    try:
        heatmap = gradcam.generate(
            image_tensor,
            predicted_index.item()
        )

        overlay = create_gradcam_overlay(
            image.resize((224, 224)),
            heatmap
        )

    finally:
        gradcam.remove_hooks()

    probability_results = {
        CLASSES[i]: round(
            probabilities[0][i].item() * 100, 2
        )
        for i in range(len(CLASSES))
    }

    return (
        predicted_class,
        confidence_score,
        overlay,
        probability_results
    )

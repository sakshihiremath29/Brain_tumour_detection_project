
import torch
from PIL import Image

from model import BrainTumorCNN
from dataset import test_dataset
from config import CLASSES
from gradcam import GradCAM, create_gradcam_overlay


# 1. Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# 2. Load trained model
model = BrainTumorCNN().to(device)

checkpoint = torch.load(
    "best_brain_tumor_cnn.pth",
    map_location=device,
    weights_only=False
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# 3. Select one test image
index = 0

image_tensor, actual_label = test_dataset[index]
image_path = test_dataset.image_paths[index]

original_image = Image.open(image_path).convert("RGB")

image_tensor = image_tensor.unsqueeze(0).to(device)

# 4. Make prediction
with torch.no_grad():
    output = model(image_tensor)
    probabilities = torch.softmax(output, dim=1)

    predicted_class = torch.argmax(
        probabilities, dim=1
    ).item()

confidence = probabilities[0, predicted_class].item() * 100

print("Actual category:", CLASSES[actual_label])
print("Predicted category:", CLASSES[predicted_class])
print("Confidence:", round(confidence, 2), "%")

# 5. Generate Grad-CAM
target_layer = model.backbone.layer4[-1]

gradcam = GradCAM(model, target_layer)

heatmap = gradcam.generate(
    image_tensor,
    predicted_class
)

# 6. Create overlay
overlay = create_gradcam_overlay(
    original_image,
    heatmap
)

# 7. Save results
original_image.save("original_mri.png")
overlay.save("gradcam_result.png")

gradcam.remove_hooks()

print("\nGrad-CAM generated successfully!")
print("Saved: original_mri.png")
print("Saved: gradcam_result.png")

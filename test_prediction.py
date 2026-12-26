from pathlib import Path
from PIL import Image

from predict import predict_image
from config import TEST_DIR

# Select the first MRI image from the test dataset
image_path = next(
    (TEST_DIR / "glioma").glob("*")
)

print("Testing image:", image_path)

# Load MRI image
image = Image.open(image_path).convert("RGB")

# Generate prediction
predicted_class, confidence, overlay, probabilities = (
    predict_image(image)
)

print("\nMRI ANALYSIS RESULTS")
print("--------------------")

print("Predicted category:", predicted_class)
print("Model confidence:", round(confidence, 2), "%")

print("\nClass probabilities:")

for category, probability in probabilities.items():
    print(category, ":", probability, "%")

# Save Grad-CAM result
overlay.save("gradcam_result.png")

print("\nGrad-CAM image saved successfully!")
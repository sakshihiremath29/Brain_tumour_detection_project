
import torch
import torch.nn.functional as F
import numpy as np
import cv2

from PIL import Image


class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        # Register forward hook
        self.forward_hook = target_layer.register_forward_hook(
            self.save_activations
        )

    def save_activations(self, module, input, output):

        self.activations = output.detach()

        # Capture gradients
        output.register_hook(self.save_gradients)

    def save_gradients(self, gradients):

        self.gradients = gradients.detach()

    def generate(self, image_tensor, class_index):

        self.model.eval()
        self.model.zero_grad()

        # Enable gradient tracking
        image_tensor = image_tensor.clone().detach().requires_grad_(True)

        # Forward pass
        output = self.model(image_tensor)

        # Select target class
        score = output[:, class_index]

        # Backward pass
        score.backward()

        # Retrieve gradients and activations
        gradients = self.gradients
        activations = self.activations

        if gradients is None or activations is None:
            raise RuntimeError(
                "Grad-CAM could not capture gradients."
            )

        # Calculate channel weights
        weights = torch.mean(
            gradients,
            dim=(2, 3),
            keepdim=True
        )

        # Generate Grad-CAM
        cam = torch.sum(
            weights * activations,
            dim=1
        )

        cam = F.relu(cam)

        # Normalize heatmap
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        # Convert to NumPy
        cam = cam.squeeze().cpu().numpy()

        return cam

    def remove_hooks(self):

        self.forward_hook.remove()


def create_gradcam_overlay(image, heatmap):

    # Convert image to RGB
    image = image.convert("RGB")

    # Resize heatmap
    heatmap = cv2.resize(
        heatmap,
        image.size
    )

    # Convert heatmap to 8-bit
    heatmap = np.uint8(255 * heatmap)

    # Apply colour map
    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    # Convert BGR to RGB
    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB
    )

    # Convert original image to NumPy
    original = np.array(image)

    # Combine original image and heatmap
    overlay = cv2.addWeighted(
        original,
        0.6,
        heatmap,
        0.4,
        0
    )

    return Image.fromarray(overlay)

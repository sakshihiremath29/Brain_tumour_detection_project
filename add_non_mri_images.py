
from pathlib import Path
from torchvision.datasets import CIFAR10

PROJECT_DIR = Path(__file__).resolve().parent
DESTINATION = PROJECT_DIR / "MRI_Verification_Dataset"

print("Downloading CIFAR-10 dataset if required...")

train_source = CIFAR10(
    root=str(PROJECT_DIR / "downloads"),
    train=True,
    download=True
)

val_source = CIFAR10(
    root=str(PROJECT_DIR / "downloads"),
    train=False,
    download=True
)

def save_images(dataset, split, count):
    folder = DESTINATION / split / "non_mri"
    folder.mkdir(parents=True, exist_ok=True)

    saved = 0

    for image, label in dataset:
        if saved >= count:
            break

        image_path = folder / f"cifar_non_mri_{saved + 1:04d}.png"

        if image_path.exists():
            continue

        image.save(image_path)
        saved += 1

    print(f"{split}: Added {saved} images")

save_images(train_source, "train", 500)
save_images(val_source, "val", 100)

print("\nImage collection completed!")

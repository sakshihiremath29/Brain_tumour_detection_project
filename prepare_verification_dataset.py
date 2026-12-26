
from pathlib import Path
import random
import shutil

# Project location
PROJECT_DIR = Path(__file__).resolve().parent

# Original MRI dataset
MRI_SOURCE = Path(
    r"C:\Users\saksh\Downloads\BDNeuro-MRI A Bangladeshi Clinical Brain Tumor MRI (1)\BDNeuro-MRI A Bangladeshi Clinical Brain Tumor MRI\Brain_Tumor_MRI_Dataset_Final"
)

# Your unrelated images folder
NON_MRI_SOURCE = Path(
    r"C:\Users\saksh\OneDrive\Desktop\NON MRI IMAGES"
)

# Destination dataset
OUTPUT_DIR = PROJECT_DIR / "MRI_Verification_Dataset"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

random.seed(42)


def get_images(folder):
    return [
        file for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
    ]


def copy_images(images, destination, prefix):
    destination.mkdir(parents=True, exist_ok=True)

    for index, image in enumerate(images):
        new_name = f"{prefix}_{index}_{image.name}"
        shutil.copy2(image, destination / new_name)


def main():

    print("Checking dataset folders...")

    if not MRI_SOURCE.exists():
        print("ERROR: Original MRI dataset not found:")
        print(MRI_SOURCE)
        return

    if not NON_MRI_SOURCE.exists():
        print("ERROR: Non-MRI images folder not found:")
        print(NON_MRI_SOURCE)
        return

    if not OUTPUT_DIR.exists():
        print("ERROR: MRI_Verification_Dataset folder not found.")
        return

    existing = [
        file for file in OUTPUT_DIR.rglob("*")
        if file.is_file()
    ]

    if existing:
        print("ERROR: Destination already contains files.")
        print("No files were copied to avoid duplicates.")
        return

    # Copy MRI images using their original splits
    for split in ["train", "val", "test"]:

        for class_name in [
            "glioma",
            "meningioma",
            "no_tumor",
            "pituitary"
        ]:

            source = MRI_SOURCE / split / class_name

            if not source.exists():
                print("ERROR: Missing MRI folder:", source)
                return

            images = get_images(source)

            copy_images(
                images,
                OUTPUT_DIR / split / "mri",
                f"{split}_{class_name}"
            )

    # Read unrelated images
    non_mri_images = get_images(NON_MRI_SOURCE)

    if len(non_mri_images) < 3:
        print("ERROR: At least 3 unrelated images are required.")
        return

    random.shuffle(non_mri_images)

    total = len(non_mri_images)

    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    splits = {
        "train": non_mri_images[:train_end],
        "val": non_mri_images[train_end:val_end],
        "test": non_mri_images[val_end:]
    }

    for split, images in splits.items():

        destination = OUTPUT_DIR / split / "non_mri"

        copy_images(
            images,
            destination,
            split
        )

    # Display results
    print("\nDATASET PREPARATION COMPLETED!")

    for split in ["train", "val", "test"]:

        mri_count = len(
            get_images(OUTPUT_DIR / split / "mri")
        )

        non_mri_count = len(
            get_images(OUTPUT_DIR / split / "non_mri")
        )

        print(
            f"{split.upper()}: "
            f"MRI = {mri_count}, "
            f"Non-MRI = {non_mri_count}"
        )

    print("\nOriginal images have not been modified.")


if __name__ == "__main__":
    main()

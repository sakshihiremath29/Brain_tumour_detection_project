
from pathlib import Path
from PIL import Image
import hashlib

from config import TRAIN_DIR, VAL_DIR, TEST_DIR, CLASSES

DATASETS = {
    "Training": TRAIN_DIR,
    "Validation": VAL_DIR,
    "Testing": TEST_DIR
}

SUPPORTED_FORMATS = {".jpg", ".jpeg", ".png", ".bmp"}

all_hashes = {}
total_images = 0
total_corrupted = 0
total_duplicates = 0

print("\n========== MRI DATASET AUDIT ==========")

for split_name, split_path in DATASETS.items():
    print(f"\n--- {split_name} Dataset ---")

    if not split_path.exists():
        print(f"ERROR: Dataset folder not found: {split_path}")
        continue

    for class_name in CLASSES:
        class_path = Path(split_path) / class_name

        if not class_path.exists():
            print(f"ERROR: Missing class folder: {class_path}")
            continue

        files = [
            file for file in class_path.iterdir()
            if file.is_file() and file.suffix.lower() in SUPPORTED_FORMATS
        ]

        corrupted = 0
        duplicates = 0

        for file in files:
            total_images += 1

            try:
                with Image.open(file) as img:
                    img.verify()

                with open(file, "rb") as image_file:
                    file_hash = hashlib.md5(image_file.read()).hexdigest()

                if file_hash in all_hashes:
                    duplicates += 1
                    total_duplicates += 1
                    print(
                        f"DUPLICATE: {file}\n"
                        f"  Matches: {all_hashes[file_hash]}"
                    )
                else:
                    all_hashes[file_hash] = file

            except Exception as error:
                corrupted += 1
                total_corrupted += 1
                print(f"CORRUPTED: {file} | {error}")

        print(
            f"{class_name}: {len(files)} images | "
            f"Corrupted: {corrupted} | Duplicates: {duplicates}"
        )

print("\n========== AUDIT SUMMARY ==========")
print(f"Total images checked: {total_images}")
print(f"Corrupted images: {total_corrupted}")
print(f"Duplicate images: {total_duplicates}")
print("========== AUDIT COMPLETE ==========")

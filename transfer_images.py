
from pathlib import Path
from PIL import Image
import shutil

PROJECT = Path(__file__).resolve().parent
DOWNLOADS = Path.home() / "Downloads"

SOURCES = {
    "NonMRI_Train": PROJECT / "MRI_Verification_Dataset" / "train" / "non_mri",
    "NonMRI_Validation": PROJECT / "MRI_Verification_Dataset" / "val" / "non_mri"
}

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

for source_name, destination in SOURCES.items():
    source = DOWNLOADS / source_name
    destination.mkdir(parents=True, exist_ok=True)

    if not source.exists():
        print(f"Folder not found: {source}")
        continue

    copied = 0

    for file in source.iterdir():
        if file.is_file() and file.suffix.lower() in EXTENSIONS:
            try:
                with Image.open(file) as img:
                    img.verify()

                target = destination / file.name

                if target.exists():
                    print(f"Already exists: {file.name}")
                    continue

                shutil.copy2(file, target)
                copied += 1

            except Exception as error:
                print(f"Skipped {file.name}: {error}")

    print(f"{source_name}: copied {copied} images")

print("\nCopy completed!")

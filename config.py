
from pathlib import Path

# Project folder
PROJECT_DIR = Path(__file__).resolve().parent

# Extracted dataset location
DATASET_DIR = Path(
    r"C:\Users\saksh\Downloads\BDNeuro-MRI A Bangladeshi Clinical Brain Tumor MRI (1)\BDNeuro-MRI A Bangladeshi Clinical Brain Tumor MRI\Brain_Tumor_MRI_Dataset_Final"
)

# Dataset splits
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

# Classification categories
CLASSES = ["glioma", "meningioma", "no_tumor", "pituitary"]

# Verify dataset
print("Dataset location:", DATASET_DIR)
print("Training folder exists:", TRAIN_DIR.exists())
print("Validation folder exists:", VAL_DIR.exists())
print("Testing folder exists:", TEST_DIR.exists())

for category in CLASSES:
    folder = TRAIN_DIR / category
    if folder.exists():
        count = sum(1 for p in folder.iterdir() if p.is_file())
        print(f"{category}: {count} files")
    else:
        print(f"Missing folder: {category}")

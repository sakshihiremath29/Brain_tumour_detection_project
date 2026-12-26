
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from config import TRAIN_DIR, VAL_DIR, TEST_DIR, CLASSES

image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

class BrainMRIDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = Path(data_dir)
        self.transform = transform
        self.classes = CLASSES
        self.image_paths = []
        self.labels = []

        for label, category in enumerate(CLASSES):
            folder = self.data_dir / category

            for path in folder.iterdir():
                if path.suffix.lower() in [
                    ".jpg", ".jpeg", ".png", ".bmp"
                ]:
                    self.image_paths.append(path)
                    self.labels.append(label)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = Image.open(
            self.image_paths[index]
        ).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return image, self.labels[index]


train_dataset = BrainMRIDataset(
    TRAIN_DIR, image_transforms
)

val_dataset = BrainMRIDataset(
    VAL_DIR, image_transforms
)

test_dataset = BrainMRIDataset(
    TEST_DIR, image_transforms
)

if __name__ == "__main__":
    print("Training images:", len(train_dataset))
    print("Validation images:", len(val_dataset))
    print("Testing images:", len(test_dataset))

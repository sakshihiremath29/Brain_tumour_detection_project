
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import csv
import math

from config import PROJECT_DIR, TEST_DIR

CSV_PATH = PROJECT_DIR / "misclassified_images.csv"

THUMB_WIDTH = 300
THUMB_HEIGHT = 260
CELL_WIDTH = 380
CELL_HEIGHT = 330


def create_contact_sheet(errors, class_name):

    columns = 3
    rows = math.ceil(len(errors) / columns)

    sheet = Image.new(
        "RGB",
        (columns * CELL_WIDTH, rows * CELL_HEIGHT),
        "#172033"
    )

    draw = ImageDraw.Draw(sheet)

    try:
        font = ImageFont.truetype("arial.ttf", 17)
        title_font = ImageFont.truetype("arial.ttf", 21)
    except OSError:
        font = ImageFont.load_default()
        title_font = font

    for index, item in enumerate(errors):

        filename = item["filename"]
        actual = item["actual_class"]
        predicted = item["predicted_class"]
        confidence = item["confidence"]

        image_path = TEST_DIR / actual / filename

        x = (index % columns) * CELL_WIDTH
        y = (index // columns) * CELL_HEIGHT

        draw.text(
            (x + 15, y + 10),
            f"Image {index + 1}",
            fill="white",
            font=title_font
        )

        if image_path.exists():

            image = Image.open(image_path).convert("RGB")
            image.thumbnail((THUMB_WIDTH, THUMB_HEIGHT))

            image_x = x + (CELL_WIDTH - image.width) // 2
            image_y = y + 40

            sheet.paste(image, (image_x, image_y))

        else:
            draw.text(
                (x + 20, y + 100),
                "Image not found",
                fill="red",
                font=font
            )

        draw.text(
            (x + 15, y + 295),
            f"Actual: {actual}",
            fill="#7DD3FC",
            font=font
        )

        draw.text(
            (x + 15, y + 315),
            f"Predicted: {predicted} ({confidence}%)",
            fill="#FCA5A5",
            font=font
        )

    output_path = PROJECT_DIR / f"{class_name}_errors.png"
    sheet.save(output_path)

    print(f"Created: {output_path}")


def main():

    with open(CSV_PATH, "r", encoding="utf-8") as file:
        errors = list(csv.DictReader(file))

    classes = ["glioma", "meningioma", "no_tumor", "pituitary"]

    for class_name in classes:

        class_errors = [
            item for item in errors
            if item["actual_class"] == class_name
        ]

        if class_errors:
            create_contact_sheet(class_errors, class_name)
            print(f"{class_name}: {len(class_errors)} incorrect images")


if __name__ == "__main__":
    main()

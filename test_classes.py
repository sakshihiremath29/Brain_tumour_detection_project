from PIL import Image
from predict import predict_image
from config import TEST_DIR

IMAGES_PER_CLASS = 10

CLASSES = [
    "glioma",
    "meningioma",
    "no_tumor",
    "pituitary"
]

total_correct = 0
total_tested = 0

print("\nBRAIN TUMOUR MODEL - CLASS TESTING")
print("=" * 45)

for actual_class in CLASSES:

    class_folder = TEST_DIR / actual_class

    image_files = sorted([
        file for file in class_folder.iterdir()
        if file.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ])[:IMAGES_PER_CLASS]

    correct = 0
    tested = 0

    print(f"\nTesting category: {actual_class}")

    for image_path in image_files:

        image = Image.open(image_path).convert("RGB")

        predicted_class, confidence, overlay, probabilities = (
            predict_image(image)
        )

        tested += 1

        if predicted_class == actual_class:
            correct += 1
            result = "CORRECT"
        else:
            result = "INCORRECT"

        print(
            f"{image_path.name}: "
            f"Predicted = {predicted_class}, "
            f"Confidence = {confidence:.2f}%, "
            f"{result}"
        )

    accuracy = (correct / tested * 100) if tested else 0

    total_correct += correct
    total_tested += tested

    print(f"Correct: {correct}/{tested}")
    print(f"Category accuracy: {accuracy:.2f}%")

print("\n" + "=" * 45)
print("FINAL TEST RESULTS")

overall_accuracy = (
    total_correct / total_tested * 100
    if total_tested else 0
)

print(f"Total images tested: {total_tested}")
print(f"Correct predictions: {total_correct}")
print(f"Incorrect predictions: {total_tested - total_correct}")
print(f"Overall accuracy: {overall_accuracy:.2f}%")

print("\nTesting completed!")
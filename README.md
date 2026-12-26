# NeuroVision AI – Brain Tumour Detection Using Explainable AI

## Project Overview
NeuroVision AI is an academic deep learning project that analyses brain MRI images and classifies them into four categories using a ResNet18 model. It also uses Grad-CAM to visually explain which image regions influenced the prediction.

## Features
- Brain MRI image upload and analysis
- Preliminary MRI image verification
- Classification into four categories:
  - Glioma
  - Meningioma
  - No Tumour
  - Pituitary
- Prediction confidence and class-wise probabilities
- Grad-CAM heatmap visualisation
- Model performance report and confusion matrix
- Streamlit-based interactive interface

## Technologies Used
- Python
- PyTorch
- ResNet18
- Streamlit
- Pillow
- NumPy
- Matplotlib
- Scikit-learn

## Model Performance
- Test accuracy: **93.59%**
- Independent test images: **889**
- Training epochs: **10**

## Installation

Clone the repository:

```bash
git clone https://github.com/sakshihiremath29/Brain_tumour_detection_project.git
cd Brain_tumour_detection_project
```

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Project Disclaimer
This project is developed for academic and educational purposes only. It is not a medical diagnostic system. Predictions and confidence scores must not be used for clinical decisions.

## Explainable AI
Grad-CAM generates heatmaps to illustrate image regions that influenced the model's prediction. These heatmaps do not represent confirmed tumour boundaries.

## Author
Developed as an academic AI/ML project.

## Latest Model Performance

### Brain Tumour Classification

- Architecture: ResNet18
- Number of classes: 4
- Test images: 889
- Test accuracy: **93.59%**
- Training epochs: 10

### MRI Image Verification

- Architecture: ResNet18
- Classes: MRI and Non-MRI
- Training images: 4,246
- Validation images: 939
- Best validation accuracy: **99.25%**
- Training epochs: 8

*Note: MRI verification accuracy is validation accuracy, not independent test accuracy.*

### Explainable AI

Grad-CAM (Gradient-weighted Class Activation Mapping) generates heatmap visualizations showing image regions that influenced the model's prediction.

### Application Features

1. MRI image verification.
2. Non-MRI image rejection.
3. Four-class brain tumour classification.
4. Prediction confidence display.
5. Grad-CAM visualization.
6. Model performance metrics and confusion matrix.

### Disclaimer

This project is an academic prototype for educational purposes only. It is not a medical diagnostic tool and must not be used for clinical decisions.
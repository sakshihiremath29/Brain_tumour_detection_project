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
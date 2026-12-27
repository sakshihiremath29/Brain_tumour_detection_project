
import io
from pathlib import Path
from textwrap import dedent

import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from predict import predict_image
from config import CLASSES


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent

CONFUSION_MATRIX_PATH = PROJECT_DIR / "confusion_matrix.png"

VERIFICATION_MODEL_PATH = (
    PROJECT_DIR / "best_mri_verification.pth"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# 2. STREAMLIT PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="NeuroVision AI",
    page_icon="🧠",
    layout="wide"
)


# --------------------------------------------------
# 3. LOAD MRI VERIFICATION MODEL
# --------------------------------------------------

@st.cache_resource
def load_verification_model():

    if not VERIFICATION_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Verification model not found: "
            f"{VERIFICATION_MODEL_PATH}"
        )

    checkpoint = torch.load(
        VERIFICATION_MODEL_PATH,
        map_location=DEVICE
    )

    model = models.resnet18(weights=None)

    features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(features, 2)
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    class_to_idx = checkpoint["class_to_idx"]

    idx_to_class = {
        index: name
        for name, index in class_to_idx.items()
    }

    return model, idx_to_class


# --------------------------------------------------
# 4. VERIFY UPLOADED IMAGE
# --------------------------------------------------

verification_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


def verify_mri_image(image):

    model, idx_to_class = load_verification_model()

    image_tensor = verification_transform(
        image
    ).unsqueeze(0)

    image_tensor = image_tensor.to(DEVICE)

    with torch.no_grad():

        outputs = model(image_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

    predicted_index = probabilities.argmax().item()

    predicted_class = idx_to_class[predicted_index]

    confidence = (
        probabilities[predicted_index].item() * 100
    )

    return predicted_class, confidence


# --------------------------------------------------
# 5. WEBSITE STYLING
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #090d20,
        #17132e,
        #101a35
    );
    color: white;
}

[data-testid="stSidebar"] {
    background-color: #11152b;
}

h1, h2, h3, p, label {
    color: white !important;
}

.hero {
    padding: 35px;
    border-radius: 20px;
    background: linear-gradient(
        120deg,
        #25205a,
        #183b70,
        #39205e
    );
    border: 1px solid #514b91;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 42px;
    font-weight: 800;
}

.hero p {
    font-size: 17px;
    color: #d7ddff !important;
}

.info-card {
    background: #191f3b;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #343b65;
    min-height: 145px;
}

.info-card h3 {
    color: #a99cff !important;
}

.stButton button {
    background: linear-gradient(
        90deg,
        #6755e8,
        #3685e8
    );
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 22px;
}

.result-card {
    background: #191f3b;
    border: 1px solid #514b91;
    border-radius: 15px;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 6. SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🧠 NeuroVision AI")

st.sidebar.caption(
    "Explainable Brain MRI Analysis"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Home",
        "About",
        "MRI Analysis",
        "Model Information"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Academic AI Project | 2026"
)


# --------------------------------------------------
# 7. HOME PAGE
# --------------------------------------------------

if page == "Home":

    st.markdown(
        """
        <div class="hero">
            <h1>Understand the Brain.<br>
            Explore the Power of AI.</h1>
            <p>An academic demonstration of brain MRI classification with Explainable Artificial Intelligence.</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.subheader("Welcome to NeuroVision AI")

    st.write(
        "Explore how deep learning can analyse brain MRI images "
        "and how Explainable AI can help visualise model predictions."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="info-card">
            <h3>🧠 AI Classification</h3>
            <p>Explore brain MRI image classification using ResNet18.</p>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="info-card">
            <h3>🔍 Explainable AI</h3>
            <p>Visualise which image regions influence model predictions.</p>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="info-card">
            <h3>📊 Model Insights</h3>
            <p>Explore model performance and evaluation results.</p>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "This is an academic research demonstration, "
        "not a medical diagnostic tool."
    )


# --------------------------------------------------
# 8. ABOUT PAGE
# --------------------------------------------------

elif page == "About":

    st.title("About the Project")

    st.write(
        "This project explores the integration of Explainable AI "
        "with brain MRI image classification."
    )

    st.subheader("Project Objectives")

    st.write("- Explore CNN-based image classification.")
    st.write("- Study brain MRI image preprocessing.")
    st.write("- Understand Grad-CAM visual explanations.")
    st.write("- Evaluate the model using appropriate metrics.")

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - PyTorch
    - ResNet18
    - Streamlit
    - OpenCV
    - NumPy
    - Matplotlib
    - Scikit-learn
    - Grad-CAM
    """)

    st.subheader("Dataset Categories")

    for category in CLASSES:
        st.write(
            f"- {category.replace('_', ' ').title()}"
        )


# --------------------------------------------------
# 9. MRI ANALYSIS PAGE
# --------------------------------------------------

elif page == "MRI Analysis":

    st.title("🧠 Brain MRI Analysis")

    st.write(
        "Upload a brain MRI image to explore the trained model's "
        "classification and Grad-CAM visualization."
    )

    uploaded_file = st.file_uploader(
        "Choose a brain MRI image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:

        try:

            image = Image.open(
                io.BytesIO(uploaded_file.getvalue())
            ).convert("RGB")

            st.subheader("Uploaded Image")

            st.image(
                image,
                caption="Uploaded Image",
                width="stretch"
            )

            if st.button(
                "Analyse MRI Image",
                width="stretch"
            ):

                try:

                    # FIRST: VERIFY IMAGE TYPE

                    with st.spinner(
                        "Checking whether the uploaded image "
                        "is a brain MRI..."
                    ):

                        verification_class, verification_confidence = (
                            verify_mri_image(image)
                        )

                    st.subheader("MRI Verification")

                    st.write(
                        "Verification result: "
                        + verification_class.replace(
                            "_", " "
                        ).upper()
                    )

                    st.write(
                        f"Verification confidence: "
                        f"{verification_confidence:.2f}%"
                    )

                    # LOW CONFIDENCE WARNING

                    if verification_confidence < 70:
                        st.warning(
                            "Low MRI verification confidence. "
                            "The uploaded image may need manual review. "
                            "This result is uncertain."
                        )

                    # REJECT NON-MRI IMAGES

                    if verification_class != "mri":

                        st.error(
                            "This image was classified as "
                            "NON-MRI. Please upload a brain MRI "
                            "image to continue."
                        )

                        st.stop()

                    # SECOND: RUN EXISTING TUMOUR CLASSIFIER

                    st.success(
                        "MRI-like image detected. "
                        "Proceeding with tumour classification."
                    )

                    with st.spinner(
                        "Analysing MRI image... Please wait."
                    ):

                        (
                            predicted_class,
                            confidence,
                            overlay,
                            probabilities
                        ) = predict_image(image)

                    st.success("Analysis completed!")

                    st.subheader("Model Prediction")

                    col1, col2 = st.columns(2)

                    with col1:

                        st.markdown(
                            dedent(f"""
                            <div class="result-card">
                                <h3>Predicted Category</h3>
                                <h2>
                                {predicted_class.replace('_', ' ').title()}
                                </h2>
                            </div>
                            """),
                            unsafe_allow_html=True
                        )

                    with col2:

                        st.markdown(
                            dedent(f"""
                            <div class="result-card">
                                <h3>Prediction Confidence</h3>
                                <h2>{confidence:.2f}%</h2>
                            </div>
                            """),
                            unsafe_allow_html=True
                        )

                    # CLASS PROBABILITIES

                    st.subheader(
                        "Class-wise Prediction Probabilities"
                    )

                    for category, probability in probabilities.items():

                        st.write(
                            f"{category.replace('_', ' ').title()}: "
                            f"{probability:.2f}%"
                        )

                        st.progress(
                            max(
                                0.0,
                                min(
                                    1.0,
                                    float(probability) / 100
                                )
                            )
                        )

                    # GRAD-CAM

                    st.subheader(
                        "Explainable AI - Grad-CAM"
                    )

                    col1, col2 = st.columns(2)

                    with col1:

                        st.image(
                            image,
                            caption="Original MRI Image",
                            width="stretch"
                        )

                    with col2:

                        st.image(
                            overlay,
                            caption="Grad-CAM Heatmap Overlay",
                            width="stretch"
                        )

                    st.info(
                        "Grad-CAM highlights image regions that influenced "
                        "the model's prediction. It does not confirm the "
                        "presence or location of a tumour."
                    )

                    st.warning(
                        "This AI prediction is for academic demonstration "
                        "only and is not a medical diagnosis."
                    )

                except Exception as error:

                    st.error(
                        f"An error occurred during analysis: {error}"
                    )

        except Exception as error:

            st.error(
                f"Unable to read the uploaded image: {error}"
            )

    else:

        st.info(
            "Please upload an MRI image to begin analysis."
        )


# --------------------------------------------------
# 10. MODEL INFORMATION PAGE
# --------------------------------------------------

elif page == "Model Information":

    st.title("Understanding Our AI Model")

    st.subheader("Model Architecture")

    st.write("""
    This project uses ResNet18, a convolutional neural network
    with pretrained ImageNet weights. The final ResNet18 block
    and modified classification layer are fine-tuned for four
    brain MRI categories.

    A separate ResNet18-based verification model checks whether
    an uploaded image resembles an MRI before tumour classification.
    """)

    st.subheader("Classification Categories")

    for category in CLASSES:

        st.write(
            f"- {category.replace('_', ' ').title()}"
        )

    # MODEL PERFORMANCE

    st.subheader("Tumour Classification Performance")

    col1, col2, col3 = st.columns(3)

    col1.metric("Test Accuracy", "93.59%")
    col2.metric("Test Images", "889")
    col3.metric("Training Epochs", "10")

    st.caption(
        "Results obtained from the independent test dataset "
        "after the improved ResNet18 training."
    )

    # CLASSIFICATION REPORT

    st.subheader("Classification Report")

    st.dataframe(
        {
            "Category": [
                "Glioma",
                "Meningioma",
                "No Tumour",
                "Pituitary"
            ],
            "Precision": [0.91, 0.92, 0.94, 0.98],
            "Recall": [0.95, 0.87, 0.97, 0.96],
            "F1-score": [0.93, 0.90, 0.96, 0.97],
            "Support": [328, 221, 118, 222]
        },
        width="stretch",
        hide_index=True
    )

    # CONFUSION MATRIX

    st.subheader("Confusion Matrix")

    st.write(
        "The confusion matrix shows how the model classified "
        "the 889 test MRI images. Rows represent actual categories "
        "and columns represent predicted categories."
    )

    if CONFUSION_MATRIX_PATH.exists():

        st.image(
            str(CONFUSION_MATRIX_PATH),
            caption="Brain MRI Classification - Confusion Matrix",
            width="stretch"
        )

    else:

        st.warning(
            "Confusion matrix image was not found. "
            "Please run python evaluate.py to generate it."
        )

    # GRAD-CAM INFORMATION

    st.subheader("Explainable AI - Grad-CAM")

    st.write("""
    Grad-CAM (Gradient-weighted Class Activation Mapping)
    creates a visual heatmap to show which image regions
    influenced a model prediction.
    """)

    st.warning(
        "This application is an academic prototype. "
        "Its predictions and confidence scores are not medical "
        "diagnoses and must not be used for clinical decisions."
    )
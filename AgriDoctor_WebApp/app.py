import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# -----------------------------
# App configuration
# -----------------------------
st.set_page_config(
    page_title="AgriDoctor | Plant Disease Detection",
    page_icon="🌿",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "agri_doctor_model.keras"
CLASS_NAMES_PATH = BASE_DIR / "class_names.json"
IMAGE_SIZE = (224, 224)

# Advice is educational and general. Adapt recommendations to local conditions.
DISEASE_INFO = {
    "Pepper,_bell___Bacterial_spot": {
        "display": "Bell Pepper — Bacterial Spot",
        "status": "Disease detected",
        "symptoms": "Small dark, water-soaked spots may appear on leaves and can become larger or develop yellowing around them.",
        "precautions": [
            "Avoid working with plants while foliage is wet.",
            "Use clean tools and remove heavily affected plant debris.",
            "Improve airflow and avoid overhead irrigation where practical.",
            "Use locally approved disease-management guidance before applying any treatment.",
        ],
    },
    "Pepper,_bell___healthy": {
        "display": "Bell Pepper — Healthy",
        "status": "Healthy class predicted",
        "symptoms": "The model did not identify one of the 14 disease categories in this image.",
        "precautions": [
            "Continue regular inspection of leaves and stems.",
            "Maintain appropriate watering and soil drainage.",
            "Keep the growing area clean and monitor for new symptoms.",
        ],
    },
    "Potato___Early_blight": {
        "display": "Potato — Early Blight",
        "status": "Disease detected",
        "symptoms": "Often associated with brown lesions, sometimes with concentric ring patterns, on older leaves.",
        "precautions": [
            "Remove badly affected plant debris and manage crop residues.",
            "Avoid prolonged leaf wetness and improve airflow.",
            "Use crop rotation and healthy planting material.",
            "Seek local agricultural guidance for approved control measures.",
        ],
    },
    "Potato___Late_blight": {
        "display": "Potato — Late Blight",
        "status": "Disease detected",
        "symptoms": "May cause rapidly expanding dark or water-soaked lesions; under humid conditions pale growth can occur on leaf undersides.",
        "precautions": [
            "Inspect plants frequently, especially during cool, wet weather.",
            "Remove infected plant material safely and avoid leaving cull piles near fields.",
            "Avoid overhead irrigation where practical.",
            "Contact a local agricultural extension officer promptly if late blight is suspected.",
        ],
    },
    "Potato___healthy": {
        "display": "Potato — Healthy",
        "status": "Healthy class predicted",
        "symptoms": "The model did not identify one of the 14 disease categories in this image.",
        "precautions": [
            "Continue routine crop monitoring.",
            "Use healthy seed tubers and maintain good field hygiene.",
            "Maintain appropriate irrigation and drainage.",
        ],
    },
    "Tomato___Bacterial_spot": {
        "display": "Tomato — Bacterial Spot",
        "status": "Disease detected",
        "symptoms": "Small dark, water-soaked spots may develop on leaves, stems or fruit, sometimes with yellowing.",
        "precautions": [
            "Avoid handling plants when foliage is wet.",
            "Remove heavily infected plant debris and sanitize tools.",
            "Use disease-free seeds or transplants.",
            "Follow locally approved recommendations for management.",
        ],
    },
    "Tomato___Early_blight": {
        "display": "Tomato — Early Blight",
        "status": "Disease detected",
        "symptoms": "Brown leaf spots may show concentric rings and often begin on older leaves.",
        "precautions": [
            "Remove affected lower leaves and manage crop debris.",
            "Mulch where suitable to reduce soil splash.",
            "Avoid overhead watering and improve plant spacing for airflow.",
            "Rotate crops and use locally recommended management practices.",
        ],
    },
    "Tomato___Late_blight": {
        "display": "Tomato — Late Blight",
        "status": "Disease detected",
        "symptoms": "Dark, water-soaked lesions can spread quickly; pale growth may be visible on leaf undersides in humid conditions.",
        "precautions": [
            "Inspect plants frequently during cool, wet weather.",
            "Remove infected plant material safely.",
            "Avoid overhead irrigation and reduce prolonged leaf wetness.",
            "Seek prompt local agricultural advice if suspected.",
        ],
    },
    "Tomato___Leaf_Mold": {
        "display": "Tomato — Leaf Mold",
        "status": "Disease detected",
        "symptoms": "Yellowish patches may appear on upper leaf surfaces, with olive-green or grayish growth underneath in humid conditions.",
        "precautions": [
            "Increase ventilation and avoid excessive humidity.",
            "Water at the soil level where possible.",
            "Remove badly affected leaves and clean crop debris.",
            "Avoid overcrowding plants.",
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "display": "Tomato — Septoria Leaf Spot",
        "status": "Disease detected",
        "symptoms": "Numerous small, circular spots may develop, often with pale centers and darker margins.",
        "precautions": [
            "Remove infected lower leaves and crop debris.",
            "Avoid splashing water onto foliage.",
            "Use mulch and maintain adequate plant spacing.",
            "Rotate crops and follow local agricultural recommendations.",
        ],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "display": "Tomato — Two-Spotted Spider Mites",
        "status": "Pest detected",
        "symptoms": "Fine pale stippling or speckling may appear on leaves; fine webbing can occur in heavier infestations.",
        "precautions": [
            "Inspect leaf undersides for mites and webbing.",
            "Monitor plants regularly, especially in hot, dry conditions.",
            "Protect beneficial insects and use locally approved integrated pest-management advice.",
            "Avoid unnecessary broad-spectrum pesticide use.",
        ],
    },
    "Tomato___Target_Spot": {
        "display": "Tomato — Target Spot",
        "status": "Disease detected",
        "symptoms": "Brown lesions can develop on leaves and may show concentric rings, giving a target-like appearance.",
        "precautions": [
            "Remove affected plant debris.",
            "Improve airflow by avoiding overcrowding.",
            "Reduce leaf wetness and avoid overhead irrigation where practical.",
            "Use locally approved disease-management guidance.",
        ],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "display": "Tomato — Tomato Yellow Leaf Curl Virus",
        "status": "Disease detected",
        "symptoms": "Leaves may become yellow, curl upward and appear smaller; plants can become stunted.",
        "precautions": [
            "Monitor for whiteflies, which can spread the virus.",
            "Remove severely affected plants according to local guidance.",
            "Use healthy seedlings and locally recommended resistant varieties where available.",
            "Manage weeds and volunteer tomato plants around the crop.",
        ],
    },
    "Tomato___Tomato_mosaic_virus": {
        "display": "Tomato — Tomato Mosaic Virus",
        "status": "Disease detected",
        "symptoms": "Leaves may show mottled light and dark green patterns, distortion or reduced growth.",
        "precautions": [
            "Use clean hands and sanitize tools between plants.",
            "Remove infected plants according to local guidance.",
            "Avoid handling plants after using tobacco products; wash hands thoroughly.",
            "Use certified disease-free seed and transplants.",
        ],
    },
    "Tomato___healthy": {
        "display": "Tomato — Healthy",
        "status": "Healthy class predicted",
        "symptoms": "The model did not identify one of the 14 disease categories in this image.",
        "precautions": [
            "Continue routine inspection of leaves, stems and fruit.",
            "Maintain appropriate watering and soil drainage.",
            "Keep the growing area clean and monitor for changes.",
        ],
    },
}


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. "
            "Place it in the same folder as app.py."
        )
    return tf.keras.models.load_model(MODEL_PATH)


def load_class_names():
    if not CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(
            f"Class mapping not found: {CLASS_NAMES_PATH.name}. "
            "Place it in the same folder as app.py."
        )
    with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
        names = json.load(file)
    if not isinstance(names, list) or len(names) != 15:
        raise ValueError("class_names.json must contain the 15 model class names in training order.")
    return names


def prepare_image(pil_image):
    image = pil_image.convert("RGB").resize(IMAGE_SIZE)
    array = np.asarray(image, dtype=np.float32)
    array = tf.keras.applications.mobilenet_v2.preprocess_input(array)
    return np.expand_dims(array, axis=0)


# -----------------------------
# User interface
# -----------------------------
st.title("🌿 AgriDoctor")
st.subheader("AI-powered plant disease detection and advisory system")
st.write(
    "Upload a clear photograph of a tomato, potato or bell pepper leaf. "
    "The model will predict one of its 15 supported categories."
)

with st.sidebar:
    st.header("About AgriDoctor")
    st.write("Model: MobileNetV2 with transfer learning")
    st.write("Supported crops: Tomato, Potato and Bell Pepper")
    st.write("Supported categories: 15")
    st.divider()
    st.caption("Educational prototype. Predictions should be confirmed by a qualified local agriculture expert.")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"],
    help="Use a clear, well-lit image showing the leaf."
)

if uploaded_file is not None:
    try:
        uploaded_image = Image.open(uploaded_file).convert("RGB")
        left, right = st.columns([1, 1])

        with left:
            st.image(uploaded_image, caption="Uploaded leaf image", use_container_width=True)

        with right:
            st.markdown("#### Image details")
            st.write(f"Image dimensions: {uploaded_image.width} × {uploaded_image.height}")
            st.write("Image format: RGB")

            if st.button("🔍 Detect plant disease", type="primary", use_container_width=True):
                with st.spinner("Analyzing the leaf image..."):
                    model = load_model()
                    class_names = load_class_names()

                    if model.output_shape[-1] != len(class_names):
                        raise ValueError(
                            "Model output count does not match class_names.json."
                        )

                    input_batch = prepare_image(uploaded_image)
                    probabilities = model.predict(input_batch, verbose=0)[0]

                    best_index = int(np.argmax(probabilities))
                    best_class = class_names[best_index]
                    confidence = float(probabilities[best_index]) * 100
                    details = DISEASE_INFO.get(best_class)

                st.success("Prediction completed")

                if details:
                    st.subheader(details["display"])
                    st.metric("Model confidence", f"{confidence:.2f}%")
                    st.write(f"**Result:** {details['status']}")

                    st.markdown("#### Possible symptoms")
                    st.write(details["symptoms"])

                    st.markdown("#### Precautions and suggested actions")
                    for item in details["precautions"]:
                        st.markdown(f"- {item}")
                else:
                    st.warning(f"Predicted class: {best_class}")
                    st.metric("Model confidence", f"{confidence:.2f}%")

                st.markdown("#### Top 3 model predictions")
                top_indices = np.argsort(probabilities)[::-1][:3]
                for idx in top_indices:
                    st.write(
                        f"**{class_names[int(idx)]}** — "
                        f"{float(probabilities[int(idx)]) * 100:.2f}%"
                    )

                st.caption(
                    "Confidence is the model's softmax score, not a guarantee that "
                    "the prediction is correct."
                )

    except Exception as error:
        st.error(f"Could not process this image: {error}")
else:
    st.info("Upload a leaf image to begin.")

st.divider()
st.caption(
    "AgriDoctor is an educational decision-support prototype. "
    "It is trained on PlantVillage images and may perform differently on real farm photographs. "
    "Do not use this prediction alone to decide pesticide or treatment applications."
)

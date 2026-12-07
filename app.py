import streamlit as st
import tensorflow as tf
import numpy as np
import json

from PIL import Image


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Leaf Disease Detection",
    page_icon="🌿",
    layout="wide"
)


# =====================================
# 2. LOAD MODELS
# =====================================

@st.cache_resource
def load_models():

    cnn = tf.keras.models.load_model(
        "leaf_disease_cnn.keras"
    )

    mobilenet = tf.keras.models.load_model(
        "leaf_disease_mobilenet.keras"
    )

    return cnn, mobilenet


cnn_model, mobilenet_model = load_models()


# =====================================
# 3. LOAD DISEASE CLASSES
# =====================================

with open("classes.json", "r") as file:
    classes = json.load(file)


# =====================================
# 4. HEADER
# =====================================

st.title("🌿 Leaf Disease Detection System")

st.write(
    "An AI-powered application that identifies "
    "plant leaf diseases using Deep Learning."
)

st.divider()


# =====================================
# 5. IMAGE UPLOAD
# =====================================

st.subheader("Upload Leaf Image")

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)


# =====================================
# 6. IMAGE PREDICTION
# =====================================

if uploaded_file is not None:

    img = Image.open(uploaded_file).convert("RGB")

    img = img.resize((128, 128))

    img_array = np.array(img)

    img_array = np.expand_dims(img_array, axis=0)

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Uploaded Image")

        st.image(
            uploaded_file,
            use_container_width=True
        )

    # =================================
    # 7. CNN PREDICTION
    # =================================

    cnn_prediction = cnn_model.predict(
        img_array,
        verbose=0
    )[0]

    cnn_index = np.argmax(cnn_prediction)

    cnn_disease = classes[cnn_index]

    cnn_confidence = float(
        cnn_prediction[cnn_index] * 100
    )

    # =================================
    # 8. MOBILENET PREDICTION
    # =================================

    mobile_prediction = mobilenet_model.predict(
        img_array,
        verbose=0
    )[0]

    mobile_index = np.argmax(mobile_prediction)

    mobile_disease = classes[mobile_index]

    mobile_confidence = float(
        mobile_prediction[mobile_index] * 100
    )

    # =================================
    # 9. DISPLAY RESULTS
    # =================================

    with col2:

        st.subheader("Prediction Results")

        st.markdown("### Custom CNN")

        st.success(cnn_disease)

        st.progress(cnn_confidence / 100)

        st.write(
            f"Confidence: {cnn_confidence:.2f}%"
        )

        st.markdown("### MobileNetV2")

        st.info(mobile_disease)

        st.progress(mobile_confidence / 100)

        st.write(
            f"Confidence: {mobile_confidence:.2f}%"
        )

    # =================================
    # 10. MODEL COMPARISON
    # =================================

    st.divider()

    st.subheader("Model Comparison")

    if cnn_disease == mobile_disease:

        st.success(
            "Both models predicted the same disease!"
        )

    else:

        st.warning(
            "The models predicted different diseases."
        )

    # =================================
    # 11. TOP 3 PREDICTIONS
    # =================================

    st.divider()

    st.subheader("Top 3 CNN Predictions")

    top_indices = np.argsort(cnn_prediction)[-3:][::-1]

    for index in top_indices:

        st.write(
            f"**{classes[index]}** — "
            f"{cnn_prediction[index] * 100:.2f}%"
        )

    st.caption(
        "Predictions are model estimates and should "
        "be verified before making plant treatment decisions."
    )


else:

    st.info(
        "Please upload a leaf image to begin disease detection."
    )


# =====================================
# 12. FOOTER
# =====================================

st.divider()

st.caption(
    "Leaf Disease Classification Project | "
    "Custom CNN vs MobileNetV2"
)
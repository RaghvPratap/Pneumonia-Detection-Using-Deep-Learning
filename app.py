import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(
        "Models/pneumonia_cnn.keras"
    )

model = load_model()

IMG_SIZE = 224

# Preprocessing function
def preprocess_image(image):

    image = image.convert("L")  # grayscale

    image = image.resize(
        (IMG_SIZE, IMG_SIZE)
    )

    image = np.array(image)

    image = image.astype("float32") / 255.0

    image = np.expand_dims(
        image,
        axis=-1
    )

    image = np.expand_dims(
        image,
        axis=0
    )

    return image

# UI
st.title("🫁 Pneumonia Detection")

st.write(
    "Upload a Chest X-Ray image to predict "
    "whether pneumonia is present."
)

uploaded_file = st.file_uploader(
    "Choose an X-Ray image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file)

    st.image(
        image,
        caption="Uploaded X-Ray",
        use_container_width=True
    )

    processed_image = preprocess_image(image)

    prediction = model.predict(
        processed_image,
        verbose=0
    )[0][0]

    if prediction > 0.5:

        st.error(
            f"⚠️ PNEUMONIA Detected\n\n"
            f"Confidence: {prediction*100:.2f}%"
        )

    else:

        st.success(
            f"✅ NORMAL\n\n"
            f"Confidence: {(1-prediction)*100:.2f}%"
        )

    st.progress(float(prediction))


    # To Run: py -3.10 -m streamlit run app.py
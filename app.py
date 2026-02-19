import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
model = tf.keras.models.load_model("transfer_model.h5")

st.title("Aerial Object Classification")
st.write("Upload an image to classify: Bird or Drone")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)[0][0]

    if prediction > 0.5:
        label = "Drone"
        confidence = prediction
    else:
        label = "Bird"
        confidence = 1 - prediction

    st.subheader(f"Prediction: {label}")
    st.write(f"Confidence: {confidence:.2f}")

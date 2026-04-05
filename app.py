import streamlit as st
from ultralytics import YOLO
from PIL import Image
import tempfile

st.title("Object Detection App")

model = YOLO("best.pt")

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image")

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        image.save(tmp.name)
        results = model(tmp.name)

    st.image(results[0].plot(), caption="Detected Objects")
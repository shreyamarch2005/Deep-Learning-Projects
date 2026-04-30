import streamlit as st
import torch
from PIL import Image

from model.model import get_model
from utils.transform import get_transform
from utils.predict import predict

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# load checkpoint
checkpoint = torch.load("Cat_Breed_Classifier/model/cat_model.pth", map_location=device)
classes = checkpoint["classes"]

model = get_model(len(classes))
model.load_state_dict(checkpoint["model_state"])
model.to(device)
model.eval()

transform = get_transform()

# UI
st.title("🐱 Cat Breed Classifier")
st.markdown("""
This app predicts the **top 3 most likely cat breeds** from an uploaded image using a deep learning model (ResNet).

⚠️ Note:
- Predictions are based on visual similarity  
- Mixed-breed cats may show lower confidence or multiple possible matches  
""")
uploaded_file = st.file_uploader("Upload a cat image", type=["jpg","png"])

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)
    st.subheader("🔍 Model Predictions")
    st.caption("The model returns the top 3 most likely breeds with confidence scores.")
    results = predict(img, model, transform, classes, device)

    if results[0][1] < 60:
        st.warning("Unknown / Mixed breed")

    st.subheader("Top Predictions:")
    for cls, conf in results:
        st.write(f"{cls}: {conf:.2f}%")
st.markdown("---")
st.markdown("""
👩‍💻 **Created by Shreya**

AI & Data Science student passionate about building real-world ML applications.  
This project demonstrates end-to-end deep learning — from training to deployment.

🚀 Built using PyTorch + Streamlit
""")
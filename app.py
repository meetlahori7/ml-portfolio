import streamlit as st
from PIL import Image
import joblib
import torch
import torch.nn as nn
from torchvision import models, transforms

st.set_page_config(page_title="Agricultural Pest Detection", page_icon="🌿")

MODEL_PATH = "models/pest_model.pkl"
NUM_CLASSES = 12


@st.cache_resource
def load_model():
    data = joblib.load(MODEL_PATH)

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    model.load_state_dict(data["model_state"])
    model.eval()

    return model, data["class_names"]


preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def predict(image, model):
    tensor = preprocess(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs[0], dim=0)
    confidence, pred_idx = torch.max(probs, 0)
    return pred_idx.item(), confidence.item()


st.title("🌿 Agricultural Pest Detection")
st.caption("ResNet18 · 12 pest classes · Transfer learning")

model, class_names = load_model()

uploaded = st.file_uploader("Upload a pest image", type=["jpg", "jpeg", "png"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    with st.spinner("Analyzing..."):
        pred_idx, confidence = predict(image, model)

    pest_name = class_names[pred_idx].replace("_", " ").title()
    st.success(f"**{pest_name}** — {confidence * 100:.1f}% confidence")

    if confidence < 0.7:
        st.warning("Low confidence — result may be unreliable.")
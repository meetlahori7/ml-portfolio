import streamlit as st
from PIL import Image
import joblib
import pandas as pd
from datetime import datetime
import torch
import torch.nn as nn
from torchvision import models, transforms

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Agricultural Pest Detection",
    page_icon="🌿",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────────────────────────
# SIMPLE STYLING
# ─────────────────────────────────────────────
st.markdown(
    """
    <style>
    .main {
        background-color: #f8fafc;
    }

    .stApp {
        background-color: #f8fafc;
        color: #1f2937;
    }

    .header {
        padding: 1.2rem 0 0.5rem 0;
        text-align: center;
    }

    .header h1 {
        margin-bottom: 0.25rem;
        color: #166534;
        font-size: 2rem;
    }

    .header p {
        margin-top: 0;
        color: #4b5563;
    }

    .card {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.04);
    }

    .result-box {
        background: white;
        border: 1px solid #d1d5db;
        border-left: 5px solid #16a34a;
        border-radius: 12px;
        padding: 1.25rem;
        text-align: center;
        margin-top: 1rem;
    }

    .result-box .label {
        font-size: 1.4rem;
        font-weight: 700;
        color: #166534;
        margin-bottom: 0.25rem;
    }

    .result-box .conf {
        color: #4b5563;
    }

    .info {
        color: #4b5563;
        font-size: 0.95rem;
        margin-bottom: 1rem;
    }

    .history-box {
        background: white;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 1rem;
        margin-top: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────
@st.cache_resource
def load_pest_model():
    pest_data = joblib.load("models/pest_model.pkl")

    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 12)

    class_names = []
    if isinstance(pest_data, dict):
        if "model_state" in pest_data:
            model.load_state_dict(pest_data["model_state"])
        class_names = pest_data.get("class_names", [])
    else:
        model.load_state_dict(pest_data)

    model.eval()
    return model, class_names


def add_prediction_history(history_list, prediction_data, max_items=20):
    item = prediction_data.copy()
    item["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    history_list.append(item)
    del history_list[:-max_items]


def download_csv(df, filename, label):
    st.download_button(label=label, data=df.to_csv(index=False), file_name=filename, mime="text/csv")


# ─────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────
if "pest_history" not in st.session_state:
    st.session_state.pest_history = []

# ─────────────────────────────────────────────
# UI HELPERS
# ─────────────────────────────────────────────
def show_confidence_warning(confidence, threshold=0.7):
    if confidence < threshold:
        st.warning(f"Low confidence: {confidence * 100:.1f}%. Please review the result carefully.")


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown(
    """
    <div class="header">
        <h1>🌿 Agricultural Pest Detection</h1>
        <p>Upload an image and detect pest type using a trained ResNet18 model.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────
# MAIN APP
# ─────────────────────────────────────────────
try:
    pest_model, class_names = load_pest_model()

    st.markdown(
        """
        <div class="card">
            <strong>Model:</strong> ResNet18 Transfer Learning<br>
            <strong>Classes:</strong> 12 pest types
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader("Upload a pest image", type=["jpg", "jpeg", "png"])

    if uploaded:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Uploaded Image", use_container_width=True)

        preprocess = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        with st.spinner("Analyzing image..."):
            img_tensor = preprocess(image).unsqueeze(0)

            with torch.inference_mode():
                outputs = pest_model(img_tensor)
                probs = torch.softmax(outputs[0], dim=0)
                confidence, pred_idx = torch.max(probs, 0)

                confidence = confidence.item()
                pred_idx = pred_idx.item()
                probs_np = probs.detach().cpu().numpy()

        label = "Pest Detected"
        if class_names and pred_idx < len(class_names):
            label = class_names[pred_idx].replace("_", " ").title()

        show_confidence_warning(confidence)

        st.markdown(
            f"""
            <div class="result-box">
                <div class="label">{label}</div>
                <div class="conf">Confidence: <strong>{confidence * 100:.2f}%</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        add_prediction_history(
            st.session_state.pest_history,
            {
                "filename": uploaded.name,
                "prediction": label,
                "confidence": confidence,
            },
        )

        if class_names:
            prob_df = pd.DataFrame(
                {
                    "Pest": [c.replace("_", " ").title() for c in class_names],
                    "Probability": probs_np,
                    "Percentage": [f"{p * 100:.2f}%" for p in probs_np],
                }
            ).sort_values("Probability", ascending=False)

            with st.expander("Prediction probabilities", expanded=False):
                st.bar_chart(prob_df.set_index("Pest")["Probability"])
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

    if st.session_state.pest_history:
        with st.expander(f"Prediction history ({len(st.session_state.pest_history)})", expanded=False):
            hist_df = pd.DataFrame(st.session_state.pest_history)
            hist_df["Confidence"] = hist_df["confidence"].apply(lambda x: f"{x * 100:.2f}%")
            st.dataframe(hist_df[["timestamp", "filename", "prediction", "Confidence"]], use_container_width=True, hide_index=True)
            download_csv(hist_df, "pest_predictions.csv", "Download history as CSV")

except Exception as e:
    st.error(f"Error loading pest model: {e}")

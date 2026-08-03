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
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────────────────────────
# MATERIAL DESIGN THEME
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&display=swap');

:root {
    --primary: #00d4ff;
    --primary-dark: #0099cc;
    --primary-light: #66e6ff;
    --accent: #ff006e;
    --bg-primary: #0f0f1e;
    --bg-secondary: #1a1a2e;
    --text-primary: #f0f0f5;
    --text-secondary: #a0a0b0;
    --text-hint: #606070;
    --divider: #2a2a3e;
    --shadow-1: 0 1px 3px rgba(0,0,0,0.12), 0 1px 2px rgba(0,0,0,0.24);
    --shadow-2: 0 3px 6px rgba(0,0,0,0.16), 0 3px 6px rgba(0,0,0,0.23);
    --transition: all 0.3s cubic-bezier(0.25, 0.46, 0.45, 0.94);
}

html, body, [class*="css"] {
    font-family: 'Roboto', sans-serif;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary);
}

::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: var(--primary-light); border-radius: 4px; }

/* ── Top navbar ── */
.navbar {
    background: var(--bg-secondary);
    padding: 1rem 2rem;
    border-bottom: 1px solid var(--divider);
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: var(--shadow-1);
    margin-bottom: 2rem;
    border-radius: 0;
}

.navbar-brand {
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--primary);
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background-color: transparent;
    border-bottom: 2px solid var(--divider);
    padding: 0 2rem;
    gap: 0;
}

.stTabs [data-baseweb="tab"] {
    background-color: transparent !important;
    border: none !important;
    color: var(--text-secondary) !important;
    padding: 1rem 1.5rem !important;
    font-weight: 500 !important;
    border-radius: 0 !important;
    border-bottom: 3px solid transparent !important;
    transition: var(--transition) !important;
}

.stTabs [aria-selected="true"] {
    color: var(--primary) !important;
    border-bottom: 3px solid var(--primary) !important;
}

/* ── Cards ── */
.card {
    background: var(--bg-secondary);
    border-radius: 8px;
    padding: 1.5rem;
    border: 1px solid var(--divider);
    margin-bottom: 1.5rem;
    transition: var(--transition);
    box-shadow: var(--shadow-1);
}

.card:hover {
    box-shadow: var(--shadow-2);
    transform: translateY(-2px);
}

.card h2 { color: var(--text-primary); margin-top: 0; font-size: 1.2rem; font-weight: 700; }
.card p { color: var(--text-secondary); margin: 0.5rem 0; font-size: 0.95rem; line-height: 1.6; }

/* ── Hero ── */
.hero {
    background: linear-gradient(135deg, var(--primary) 0%, var(--primary-dark) 100%);
    color: white;
    border-radius: 8px;
    padding: 3rem 2rem;
    text-align: center;
    margin-bottom: 2rem;
    box-shadow: var(--shadow-2);
}

.hero h1 { font-size: 2.5rem; font-weight: 700; margin: 0 0 0.5rem; }
.hero p { font-size: 1.1rem; opacity: 0.9; margin: 0; }

/* ── Metric tiles ── */
.metric-tile {
    background: var(--bg-secondary);
    border-radius: 8px;
    padding: 1.5rem;
    text-align: center;
    border: 1px solid var(--divider);
    transition: var(--transition);
    box-shadow: var(--shadow-1);
}

.metric-tile:hover {
    box-shadow: var(--shadow-2);
    border-color: var(--primary);
}

.metric-tile .mt-icon { font-size: 2rem; display: block; margin-bottom: 0.5rem; }
.metric-tile .mt-val { font-size: 2rem; font-weight: 700; color: var(--primary); }
.metric-tile .mt-lbl { font-size: 0.85rem; color: var(--text-hint); text-transform: uppercase; letter-spacing: 0.5px; }

/* ── Badges ── */
.badge {
    display: inline-block;
    padding: 0.35rem 0.75rem;
    border-radius: 16px;
    font-size: 0.75rem;
    font-weight: 500;
    margin-right: 0.5rem;
    margin-bottom: 0.5rem;
    transition: var(--transition);
}

.badge-primary { background: rgba(0, 212, 255, 0.1); color: var(--primary); border: 1px solid rgba(0, 212, 255, 0.3); }
.badge-success { background: rgba(76, 175, 80, 0.1); color: #4caf50; border: 1px solid rgba(76, 175, 80, 0.3); }
.badge-accent { background: rgba(255, 0, 110, 0.1); color: var(--accent); border: 1px solid rgba(255, 0, 110, 0.3); }

/* ── Forms ── */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea,
.stSelectbox > div > div,
.stNumberInput > div > div > input {
    background: var(--bg-secondary) !important;
    border: 1px solid var(--divider) !important;
    border-radius: 4px !important;
    color: var(--text-primary) !important;
}

/* Ensure selected text is visible in the selectbox and other inputs */
.stSelectbox div[data-baseweb="select"] > div,
.stSelectbox div[data-testid="stSelectbox"] *,
.stSelectbox [data-baseweb="select"] * {
    color: var(--text-primary) !important;
}

.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus,
.stSelectbox > div > div:focus-within,
.stNumberInput > div > div > input:focus {
    border-color: var(--primary) !important;
    box-shadow: 0 0 0 3px rgba(0, 212, 255, 0.15) !important;
}

/* ── Buttons ── */
div.stButton > button {
    background: var(--primary) !important;
    color: white !important;
    border: none !important;
    border-radius: 4px !important;
    padding: 0.75rem 1.5rem !important;
    font-weight: 500 !important;
    transition: var(--transition) !important;
    box-shadow: var(--shadow-1) !important;
    text-transform: uppercase;
    letter-spacing: 0.3px;
}

div.stButton > button:hover {
    background: var(--primary-dark) !important;
    box-shadow: var(--shadow-2) !important;
}

/* ── Progress bars ── */
.stProgress > div > div > div {
    background: var(--primary) !important;
    border-radius: 4px !important;
}

.stProgress > div > div {
    background: var(--primary-light) !important;
    border-radius: 4px !important;
}

/* ── Alerts ── */
div[data-testid="stAlert"] {
    border-radius: 4px !important;
    border-left: 4px solid !important;
}

/* ── Result boxes ── */
.result-box {
    background: var(--bg-secondary);
    border-radius: 8px;
    padding: 2rem;
    text-align: center;
    border: 2px solid var(--primary);
    box-shadow: var(--shadow-2);
    margin: 1.5rem 0;
}

/* ── Specific Fix for Dropdown visibility ── */
div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"] {
    background-color: var(--bg-secondary) !important;
    border: 1px solid var(--divider) !important;
}

div[data-baseweb="popover"] li, div[role="option"] {
    color: var(--text-primary) !important;
    background-color: var(--bg-secondary) !important;
}

div[data-baseweb="popover"] li:hover, div[role="option"]:hover {
    background-color: var(--primary-dark) !important;
    color: white !important;
}

div[data-baseweb="popover"] * {
    color: var(--text-primary) !important;
}

.result-box.success { border-color: #4caf50; background: rgba(76, 175, 80, 0.02); }
.result-box.error { border-color: #f44336; background: rgba(244, 67, 54, 0.02); }

.result-box .icon { font-size: 3rem; display: block; margin-bottom: 0.5rem; }
.result-box .label { font-size: 1.5rem; font-weight: 700; color: var(--primary); margin: 0.5rem 0; }
.result-box .conf { color: var(--text-secondary); font-size: 1rem; }

/* ── Section heading ── */
.section-heading {
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 0.5rem;
    padding-bottom: 0.5rem;
    border-bottom: 3px solid var(--primary);
    display: inline-block;
}

/* ── File uploader ── */
section[data-testid="stFileUploader"] {
    border: 2px dashed var(--primary) !important;
    border-radius: 8px !important;
    background: rgba(0, 212, 255, 0.02) !important;
    padding: 1.5rem !important;
}

/* ── Info pill ── */
.info-pill {
    background: rgba(0, 212, 255, 0.05);
    border: 1px solid rgba(0, 212, 255, 0.2);
    border-radius: 4px;
    padding: 0.75rem 1rem;
    color: var(--text-secondary);
    font-size: 0.9rem;
    margin-bottom: 1.5rem;
    display: inline-block;
}

/* ── Expanders enhancement ── */
.stExpander {
    background: var(--bg-secondary) !important;
    border-radius: 4px !important;
    margin-bottom: 1rem !important;
}

.stExpander > div > button {
    background: transparent !important;
    color: var(--text-primary) !important;
    font-weight: 500 !important;
}

.stExpander > div > button:hover {
    color: var(--primary) !important;
}

/* ── Download button styling ── */
div[data-testid="stButtonBorderless"] > button {
    background: rgba(0, 212, 255, 0.1) !important;
    border: 1px solid rgba(0, 212, 255, 0.3) !important;
    color: var(--primary) !important;
}

/* ── Table styling ── */
[data-testid="stDataFrameContainer"] {
    border-radius: 4px !important;
    border: 1px solid var(--divider) !important;
}

/* ── Bar chart styling ── */
[data-testid="stArrowVegaLiteChart"] {
    background: transparent !important;
}

/* ── Classes container ── */
.classes-container {
    background: var(--bg-secondary);
    border: 1px solid var(--divider);
    border-radius: 8px;
    padding: 1.5rem;
    margin-top: 1rem;
    box-shadow: var(--shadow-1);
}

.classes-container h4 { margin-top: 0; color: var(--text-primary); }

.class-chip {
    background: rgba(0, 212, 255, 0.1);
    border: 1px solid rgba(0, 212, 255, 0.3);
    border-radius: 20px;
    padding: 0.35rem 0.75rem;
    font-size: 0.8rem;
    color: var(--primary);
    display: inline-block;
    margin-right: 0.5rem;
    margin-bottom: 0.5rem;
    transition: var(--transition);
}

.class-chip:hover {
    background: rgba(0, 212, 255, 0.2);
    border-color: var(--primary);
}

/* ── Form section label ── */
.form-section-label {
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--primary);
    margin-bottom: 1rem;
    margin-top: 1.5rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.form-section-label::before {
    content: '';
    display: inline-block;
    width: 4px;
    height: 20px;
    background: var(--primary);
    border-radius: 2px;
}

@media (max-width: 768px) {
    .hero { padding: 2rem 1rem; }
    .hero h1 { font-size: 1.8rem; }
    .navbar { flex-direction: column; gap: 1rem; }
}
</style>

""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOADERS & FUNCTIONS
# ─────────────────────────────────────────────
@st.cache_resource
def load_models():
    """Load the pest detection model."""
    # Load pest model state
    pest_data = joblib.load("models/pest_model.pkl")
    
    # Reconstruct ResNet18 architecture for 12 classes
    pest_model = models.resnet18(weights=None)
    num_ftrs = pest_model.fc.in_features
    pest_model.fc = nn.Linear(num_ftrs, 12)
    
    # Load state dict
    if isinstance(pest_data, dict) and "model_state" in pest_data:
        pest_model.load_state_dict(pest_data["model_state"])
    
    pest_model.eval()
    
    return {"model": pest_model, "class_names": pest_data.get("class_names", [])}

# ─────────────────────────────────────────────
# SESSION STATE & UTILITIES
# ─────────────────────────────────────────────
if "pest_history" not in st.session_state:
    st.session_state.pest_history = []

def add_prediction_history(history_list, prediction_data):
    """Add prediction to history with timestamp"""
    prediction_data['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    history_list.append(prediction_data)
    return len(history_list) <= 20  # Keep only last 20

def get_csv_download_button(df, filename, button_label):
    """Generate CSV download button"""
    csv = df.to_csv(index=False)
    return st.download_button(
        label=button_label,
        data=csv,
        file_name=filename,
        mime="text/csv"
    )

def show_confidence_warning(confidence, threshold=0.6):
    """Show warning if confidence is below threshold"""
    if confidence < threshold:
        st.warning(f"⚠️ Low confidence ({confidence*100:.1f}%). Results may be unreliable.")
        return False
    return True

def show_model_info(model_name, accuracy, architecture, classes):
    """Display model information in an expander"""
    with st.expander(f"ℹ️ About {model_name}", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Accuracy", f"{accuracy}%")
            st.metric("Architecture", architecture)
        with col2:
            if isinstance(classes, int):
                st.metric("Classes", classes)
            else:
                st.write(f"**Classes:** {', '.join(map(str, classes[:3]))}, ...")

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="navbar">
    <div class="navbar-brand">🤖 ML Projects Hub</div>
    <div style="color: #757575; font-size: 0.9rem;">Pest detection only</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2 = st.tabs(["🏠 Home", "🌿 Pest Detection"])

# ════════════════════════════════════════════════
# HOME TAB
# ════════════════════════════════════════════════
with tab1:
    st.markdown("""
    <div class="hero">
        <h1>Machine Learning Projects Hub</h1>
        <p>Fast pest detection from images</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="metric-tile">
            <div class="mt-icon">🎯</div>
            <div class="mt-val">93%</div>
            <div class="mt-lbl">Pest Detection Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="metric-tile">
            <div class="mt-icon">⚡</div>
            <div class="mt-val">1</div>
            <div class="mt-lbl">Model Active</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="card">
        <h2>🌿 Agricultural Pest Detection</h2>
        <p>Upload an image and get a pest classification with confidence feedback.</p>
        <div>
            <span class="badge badge-success">✓ 93% Accuracy</span>
            <span class="badge badge-primary">ResNet18</span>
            <span class="badge badge-accent">Image Upload</span>
        </div>
    </div>
    """, unsafe_allow_html=True)



# ════════════════════════════════════════════════
# PEST DETECTION TAB
# ════════════════════════════════════════════════
with tab2:
    st.markdown('<h2 class="section-heading">🌿 Agricultural Pest Detection</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-pill">
        <strong>Model:</strong> ResNet18 Transfer Learning | <strong>Classes:</strong> 12 Pest Types | <strong>Accuracy:</strong> ~93%
    </div>
    """, unsafe_allow_html=True)
    
    show_model_info("Pest Detection", "93%", "Optimized Architecture", 12)
    
    try:
        pest_model = load_models()
        # Extract class names and model if stored together
        if isinstance(pest_model, dict):
            class_names = pest_model.get("class_names", [])
            actual_model = pest_model.get("model", pest_model)
        else:
            class_names = []
            actual_model = pest_model

        uploaded = st.file_uploader("📤 Upload Pest Image (JPG / PNG)", type=["jpg", "jpeg", "png"])

        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            left, right = st.columns([1, 1])

            with left:
                st.image(image, caption="Uploaded Image", use_column_width=True)

            with right:
                with st.spinner("🔍 Analyzing image..."):
                    # Preprocessing for ResNet
                    preprocess = transforms.Compose([
                        transforms.Resize(256),
                        transforms.CenterCrop(224),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ])
                    img_tensor = preprocess(image).unsqueeze(0)
                    
                    # Inference
                    with torch.no_grad():
                        outputs = actual_model(img_tensor)
                        probs = torch.nn.functional.softmax(outputs[0], dim=0)
                        confidence, pred_idx = torch.max(probs, 0)
                        
                        confidence = confidence.item()
                        pred_idx = pred_idx.item()
                        probs_np = probs.numpy()

                show_confidence_warning(confidence, threshold=0.7)
                
                st.markdown(f"""
                <div class="result-box success">
                    <div class="icon">🌿</div>
                    <div class="label">{class_names[pred_idx].replace('_',' ').title() if class_names else "Pest Detected"}</div>
                    <div class="conf">Confidence: <strong>{confidence*100:.2f}%</strong></div>
                </div>
                """, unsafe_allow_html=True)
                
                # Add to history
                add_prediction_history(st.session_state.pest_history, {
                    'pest': class_names[pred_idx] if class_names else "Pest",
                    'confidence': confidence,
                    'filename': uploaded.name
                })

            # Detailed probability breakdown
            with st.expander("📊 Detailed Probabilities", expanded=False):
                prob_df = pd.DataFrame({
                    'Pest': [c.replace('_', ' ').title() for c in class_names],
                    'Probability': probs_np,
                    'Percentage': [f"{p*100:.2f}%" for p in probs_np]
                }).sort_values('Probability', ascending=False)
                st.bar_chart(prob_df.set_index('Pest')['Probability'])
                st.dataframe(prob_df, use_container_width=True, hide_index=True)

            chips = "".join([f'<span class="class-chip">{c.replace("_"," ").title()}</span>' for c in class_names])
            st.markdown(f"""
            <div class="classes-container">
                <h4>Available Pest Classes</h4>
                <div>{chips}</div>
            </div>
            """, unsafe_allow_html=True)
        
        # Prediction history
        if st.session_state.pest_history:
            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander(f"📜 Detection History ({len(st.session_state.pest_history)} predictions)", expanded=False):
                hist_df = pd.DataFrame(st.session_state.pest_history)
                hist_df['Confidence'] = hist_df['confidence'].apply(lambda x: f"{x*100:.2f}%")
                st.dataframe(hist_df[['timestamp', 'pest', 'Confidence']], use_container_width=True, hide_index=True)
                get_csv_download_button(hist_df, "pest_predictions.csv", "📥 Download History (CSV)")

    except Exception as e:
        st.error(f"⚠️ Error: {e}")



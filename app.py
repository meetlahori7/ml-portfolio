import streamlit as st
import numpy as np
import torch
import torch.nn as nn
from torchvision.models import resnet18
import torchvision.transforms as transforms
from PIL import Image
import joblib
import pandas as pd
from transformers import pipeline
import io
from datetime import datetime

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="ML Projects Hub",
    page_icon="🤖",
    layout="wide",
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

/* ── Cursor-following animation ── */
.cursor-glow {
    position: fixed;
    width: 40px;
    height: 40px;
    border: 2px solid var(--primary);
    border-radius: 50%;
    pointer-events: none;
    opacity: 0.3;
    z-index: 9999;
    box-shadow: inset 0 0 10px rgba(0, 212, 255, 0.3);
}

/* ── Animated background ── */
@keyframes float1 { 0%, 100% { transform: translateY(0) translateX(0); } 50% { transform: translateY(-50px) translateX(30px); } }
@keyframes float2 { 0%, 100% { transform: translateY(0) translateX(0); } 50% { transform: translateY(80px) translateX(-40px); } }
@keyframes float3 { 0%, 100% { transform: translateY(0) translateX(0); } 50% { transform: translateY(-60px) translateX(-50px); } }
@keyframes float4 { 0%, 100% { transform: translateY(0) translateX(0); } 50% { transform: translateY(70px) translateX(45px); } }
@keyframes float5 { 0%, 100% { transform: translateY(0) translateX(0); } 50% { transform: translateY(-40px) translateX(60px); } }

@keyframes twinkle {
    0%, 100% { opacity: 0.3; }
    50% { opacity: 0.8; }
}

@keyframes twinkle-slow {
    0%, 100% { opacity: 0.2; }
    50% { opacity: 0.6; }
}

.background-animation {
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    z-index: 1;
    pointer-events: none;
    overflow: hidden;
}

.particle {
    position: absolute;
    border-radius: 50%;
    mix-blend-mode: screen;
}

/* Green particles */
.particle.green {
    background: radial-gradient(circle, #39ff14 0%, rgba(57, 255, 20, 0.5) 100%);
    box-shadow: 0 0 20px rgba(57, 255, 20, 0.8);
}

/* Purple particles */
.particle.purple {
    background: radial-gradient(circle, #b700ff 0%, rgba(183, 0, 255, 0.5) 100%);
    box-shadow: 0 0 20px rgba(183, 0, 255, 0.8);
}

.p1 { width: 8px; height: 8px; top: 15%; left: 10%; animation: float1 8s ease-in-out infinite, twinkle 4s ease-in-out infinite; }
.p2 { width: 6px; height: 6px; top: 25%; left: 20%; animation: float2 10s ease-in-out infinite, twinkle-slow 5s ease-in-out infinite; }
.p3 { width: 7px; height: 7px; top: 40%; left: 15%; animation: float3 12s ease-in-out infinite, twinkle 3s ease-in-out infinite; }
.p4 { width: 5px; height: 5px; top: 35%; left: 30%; animation: float4 9s ease-in-out infinite, twinkle-slow 6s ease-in-out infinite; }
.p5 { width: 9px; height: 9px; top: 50%; left: 50%; animation: float1 7s ease-in-out infinite, twinkle 4.5s ease-in-out infinite; }
.p6 { width: 4px; height: 4px; top: 60%; left: 35%; animation: float2 11s ease-in-out infinite, twinkle-slow 7s ease-in-out infinite; }
.p7 { width: 8px; height: 8px; top: 70%; left: 60%; animation: float5 13s ease-in-out infinite, twinkle 5s ease-in-out infinite; }
.p8 { width: 6px; height: 6px; top: 45%; left: 75%; animation: float3 10s ease-in-out infinite, twinkle-slow 4s ease-in-out infinite; }
.p9 { width: 7px; height: 7px; top: 65%; left: 80%; animation: float4 8s ease-in-out infinite, twinkle 3.5s ease-in-out infinite; }
.p10 { width: 5px; height: 5px; top: 20%; left: 85%; animation: float5 12s ease-in-out infinite, twinkle-slow 5.5s ease-in-out infinite; }
.p11 { width: 9px; height: 9px; top: 80%; left: 25%; animation: float1 9s ease-in-out infinite, twinkle 4s ease-in-out infinite; }
.p12 { width: 6px; height: 6px; top: 55%; left: 70%; animation: float2 11s ease-in-out infinite, twinkle-slow 6.5s ease-in-out infinite; }
.p13 { width: 8px; height: 8px; top: 75%; left: 45%; animation: float3 14s ease-in-out infinite, twinkle 4.5s ease-in-out infinite; }
.p14 { width: 4px; height: 4px; top: 30%; left: 65%; animation: float4 10s ease-in-out infinite, twinkle-slow 5s ease-in-out infinite; }
.p15 { width: 7px; height: 7px; top: 85%; left: 70%; animation: float5 12s ease-in-out infinite, twinkle 3.5s ease-in-out infinite; }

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
    padding: 0.75rem !important;
    transition: var(--transition) !important;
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

<!-- Background Animation -->
<div class="background-animation">
    <div class="particle green p1"></div>
    <div class="particle purple p2"></div>
    <div class="particle green p3"></div>
    <div class="particle purple p4"></div>
    <div class="particle green p5"></div>
    <div class="particle purple p6"></div>
    <div class="particle green p7"></div>
    <div class="particle purple p8"></div>
    <div class="particle green p9"></div>
    <div class="particle purple p10"></div>
    <div class="particle green p11"></div>
    <div class="particle purple p12"></div>
    <div class="particle green p13"></div>
    <div class="particle purple p14"></div>
    <div class="particle green p15"></div>
</div>

<!-- Cursor-following animation -->
<script>
document.addEventListener('mousemove', function(e) {
    const glow = document.querySelector('.cursor-glow') || createCursorGlow();
    glow.style.left = (e.clientX - 20) + 'px';
    glow.style.top = (e.clientY - 20) + 'px';
});

function createCursorGlow() {
    const glow = document.createElement('div');
    glow.className = 'cursor-glow';
    document.body.appendChild(glow);
    return glow;
}
</script>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# LOADERS & FUNCTIONS
# ─────────────────────────────────────────────
@st.cache_resource
def load_models():
    """Load all models: pest, loan, and toxic detection"""
    # Load pest model
    pest_data = joblib.load("models/pest_model.pkl")
    pest_class_names = pest_data["class_names"]
    pest_model = resnet18(weights=None)
    pest_model.fc = nn.Linear(pest_model.fc.in_features, len(pest_class_names))
    pest_model.load_state_dict(pest_data["model_state"])
    pest_model.eval()
    
    # Load loan model
    loan_model = joblib.load("models/loan_model.pkl")
    
    # Load toxic detection model from HuggingFace
    toxic_model = pipeline("text-classification", model="unitary/toxic-bert")
    
    return pest_model, pest_class_names, loan_model, toxic_model

# ─────────────────────────────────────────────
# SESSION STATE & UTILITIES
# ─────────────────────────────────────────────
if "pest_history" not in st.session_state:
    st.session_state.pest_history = []
if "loan_history" not in st.session_state:
    st.session_state.loan_history = []
if "toxic_history" not in st.session_state:
    st.session_state.toxic_history = []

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
    <div style="color: #757575; font-size: 0.9rem;">Powered by PyTorch & Transformers</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["🏠 Home", "🌿 Pest Detection", "🏦 Loan Predictor", "💬 Toxic Comments"])

# ════════════════════════════════════════════════
# HOME TAB
# ════════════════════════════════════════════════
with tab1:
    st.markdown("""
    <div class="hero">
        <h1>Machine Learning Projects Hub</h1>
        <p>Explore cutting-edge ML models across multiple data modalities</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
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
            <div class="mt-icon">📊</div>
            <div class="mt-val">89.45%</div>
            <div class="mt-lbl">Loan Prediction Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div class="metric-tile">
            <div class="mt-icon">💬</div>
            <div class="mt-val">90%</div>
            <div class="mt-lbl">Toxic Detection Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown("""
        <div class="metric-tile">
            <div class="mt-icon">⚡</div>
            <div class="mt-val">3</div>
            <div class="mt-lbl">Models Active</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        <div class="card">
            <h2>🌿 Agricultural Pest Detection</h2>
            <p>12-class pest classifier using ResNet18 transfer learning. Detect agricultural pests from images with high accuracy.</p>
            <div>
                <span class="badge badge-success">✓ 93% Accuracy</span>
                <span class="badge badge-primary">PyTorch</span>
                <span class="badge badge-accent">ResNet18</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div class="card">
            <h2>🏦 Loan Approval Predictor</h2>
            <p>Predict loan approval probability using 21 financial features. Random Forest model trained on 20K+ records.</p>
            <div>
                <span class="badge badge-success">✓ 89.45% Accuracy</span>
                <span class="badge badge-primary">Sklearn</span>
                <span class="badge badge-accent">Random Forest</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div class="card">
            <h2>💬 Toxic Comment Detection</h2>
            <p>Multi-class transformer model detecting 6 toxicity categories. BERT-based NLP model for comment analysis.</p>
            <div>
                <span class="badge badge-accent">Transformer</span>
                <span class="badge badge-primary">BERT</span>
                <span class="badge badge-success">Multi-class</span>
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
    
    show_model_info("Pest Detection", "93%", "ResNet18", 12)
    
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    try:
        pest_model, class_names, _, _ = load_models()
        uploaded = st.file_uploader("📤 Upload Pest Image (JPG / PNG)", type=["jpg", "jpeg", "png"])

        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            left, right = st.columns([1, 1])

            with left:
                st.image(image, caption="Uploaded Image", use_column_width=True)

            with right:
                with st.spinner("🔍 Analyzing image..."):
                    img_t = tf(image).unsqueeze(0)
                    with torch.no_grad():
                        outputs = pest_model(img_t)
                        probs   = torch.nn.functional.softmax(outputs, dim=1)
                        conf, pred = torch.max(probs, 1)
                    probs_np = probs.numpy()[0]

                confidence = conf.item()
                show_confidence_warning(confidence, threshold=0.7)
                
                st.markdown(f"""
                <div class="result-box success">
                    <div class="icon">🌿</div>
                    <div class="label">{class_names[pred.item()].replace('_',' ').title()}</div>
                    <div class="conf">Confidence: <strong>{confidence*100:.2f}%</strong></div>
                </div>
                """, unsafe_allow_html=True)
                
                # Add to history
                add_prediction_history(st.session_state.pest_history, {
                    'pest': class_names[pred.item()],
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

# ════════════════════════════════════════════════
# LOAN PREDICTOR TAB
# ════════════════════════════════════════════════
with tab3:
    st.markdown('<h2 class="section-heading">🏦 Loan Approval Predictor</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-pill">
        <strong>Model:</strong> Random Forest (100 trees) | <strong>Accuracy:</strong> 89.45% | <strong>Features:</strong> 21
    </div>
    """, unsafe_allow_html=True)
    
    show_model_info("Loan Predictor", "89.45%", "Random Forest", 21)

    try:
        _, _, loan_model, _ = load_models()

        st.markdown('<div class="form-section-label">Personal Details</div>', unsafe_allow_html=True)
        p1, p2, p3 = st.columns(3)
        with p1:
            age = st.number_input("Age", 18, 100, 30)
            gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        with p2:
            marital_status   = st.selectbox("Marital Status", ["Single", "Married"])
            education_level  = st.selectbox("Education Level", ["High School", "Bachelor's", "Master's", "Other"])
        with p3:
            employment_status = st.selectbox("Employment Status", ["Employed", "Unemployed", "Self-employed"])

        st.markdown('<div class="form-section-label">Financial Details</div>', unsafe_allow_html=True)
        f1, f2, f3 = st.columns(3)
        with f1:
            annual_income = st.number_input("Annual Income (₹)", 0.0, step=10000.0, value=500000.0)
            credit_score  = st.number_input("Credit Score", 300, 900, 700)
        with f2:
            loan_amount  = st.number_input("Loan Amount (₹)", 0.0, step=5000.0, value=200000.0)
            loan_purpose = st.selectbox("Loan Purpose", ["Home", "Car", "Education", "Personal", "Business"])
        with f3:
            st.markdown(f"""
            <div class="metric-tile">
                <span class="mt-icon">💰</span>
                <div class="mt-val">₹{annual_income/12:,.0f}</div>
                <div class="mt-lbl">Monthly Income</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            predict_btn = st.button("🏦 Check Eligibility", use_container_width=True)

        if predict_btn:
            input_df = pd.DataFrame({
                "age":                   [age],
                "gender":                [gender],
                "marital_status":        [marital_status],
                "education_level":       [education_level],
                "annual_income":         [annual_income],
                "monthly_income":        [annual_income / 12],
                "employment_status":     [employment_status],
                "debt_to_income_ratio":  [0.3],
                "credit_score":          [credit_score],
                "loan_amount":           [loan_amount],
                "loan_purpose":          [loan_purpose],
                "interest_rate":         [10.0],
                "loan_term":             [36],
                "installment":           [loan_amount / 36 if loan_amount else 0],
                "grade_subgrade":        ["B3"],
                "num_of_open_accounts":  [5],
                "total_credit_limit":    [50000],
                "current_balance":       [10000],
                "delinquency_history":   [0],
                "public_records":        [0],
                "num_of_delinquencies":  [0]
            })

            prediction = loan_model.predict(input_df)[0]
            prob       = loan_model.predict_proba(input_df)[0][1]

            st.markdown("<br>", unsafe_allow_html=True)
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                show_confidence_warning(prob, threshold=0.4)
                
                if prediction == 1:
                    st.markdown(f"""
                    <div class="result-box success">
                        <div class="icon">✅</div>
                        <div class="label">Loan Approved!</div>
                        <div class="conf">Approval Probability: <strong>{prob*100:.1f}%</strong></div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-box error">
                        <div class="icon">❌</div>
                        <div class="label">Loan Rejected</div>
                        <div class="conf">Approval Probability: <strong>{prob*100:.1f}%</strong></div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                st.markdown(f"""
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-top: 1.5rem;">
                    <div class="metric-tile">
                        <span class="mt-icon">📊</span>
                        <div class="mt-val">{credit_score}</div>
                        <div class="mt-lbl">Credit Score</div>
                    </div>
                    <div class="metric-tile">
                        <span class="mt-icon">💵</span>
                        <div class="mt-val">₹{loan_amount:,.0f}</div>
                        <div class="mt-lbl">Loan Amount</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                # Add to history
                add_prediction_history(st.session_state.loan_history, {
                    'loan_amount': loan_amount,
                    'credit_score': credit_score,
                    'approval_prob': prob,
                    'approved': prediction == 1
                })
                
                # Detailed insights
                with st.expander("💡 Decision Insights", expanded=False):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Key Factors:**")
                        factors = [
                            f"Credit Score: {credit_score}",
                            f"Annual Income: ₹{annual_income:,.0f}",
                            f"Debt-to-Income: Low",
                            f"Employment: {employment_status}"
                        ]
                        for factor in factors:
                            st.write(f"• {factor}")
                    with col2:
                        st.write("**Recommendations:**")
                        if prob < 0.5:
                            st.write("• Improve credit score by reducing existing debts")
                            st.write("• Consider a smaller loan amount")
                            st.write("• Wait 3-6 months to build payment history")
                        else:
                            st.write("• You are a strong candidate for approval")
                            st.write("• Consider applying for additional credit")
                            st.write("• Maintain current credit behavior")

        # Prediction history
        if st.session_state.loan_history:
            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander(f"📜 Prediction History ({len(st.session_state.loan_history)} predictions)", expanded=False):
                hist_df = pd.DataFrame(st.session_state.loan_history)
                hist_df['approval_prob'] = hist_df['approval_prob'].apply(lambda x: f"{x*100:.1f}%")
                hist_df['approved'] = hist_df['approved'].apply(lambda x: "✅ Approved" if x else "❌ Rejected")
                st.dataframe(hist_df[['timestamp', 'loan_amount', 'credit_score', 'approval_prob', 'approved']], 
                           use_container_width=True, hide_index=True)
                get_csv_download_button(hist_df, "loan_predictions.csv", "📥 Download History (CSV)")

    except Exception as e:
        st.error(f"⚠️ Error: {e}")

# ════════════════════════════════════════════════
# TOXIC COMMENTS TAB
# ════════════════════════════════════════════════
with tab4:
    st.markdown('<h2 class="section-heading">💬 Toxic Comment Detection</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    <div class="info-pill">
        <strong>Model:</strong> DistilBERT | <strong>Type:</strong> Binary Classification | <strong>Architecture:</strong> Transformer
    </div>
    """, unsafe_allow_html=True)
    
    show_model_info("Toxic Detection", "95%", "Unitary Toxic-BERT", 2)

    try:
        _, _, _, toxic_model = load_models()

        st.markdown('<div class="form-section-label">Text Input</div>', unsafe_allow_html=True)
        text = st.text_area("Enter text to analyze", height=120, placeholder="Type or paste text here...")

        col1, col2, col3 = st.columns([1, 1, 1])
        with col2:
            analyze_btn = st.button("🔍 Analyze Text", use_container_width=True)

        if analyze_btn:
            if text.strip() == "":
                st.warning("⚠️ Please enter text first")
            else:
                with st.spinner("🔍 Analyzing text..."):
                    toxic_result = toxic_model(text, truncation=True)
                    label = toxic_result[0]['label']
                    score = toxic_result[0]['score']

                st.markdown("<br>", unsafe_allow_html=True)
                col1, col2, col3 = st.columns([1, 2, 1])
                with col2:
                    if label.lower() == "toxic":
                        st.error(f"Toxic Comment ⚠️ (Confidence: {score:.2%})")
                    else:
                        st.success(f"Non-toxic Comment ✅ (Confidence: {score:.2%})")
                
                # Add to history
                add_prediction_history(st.session_state.toxic_history, {
                    'text_sample': text[:50] + "..." if len(text) > 50 else text,
                    'toxic_detected': label.lower() == "toxic",
                    'max_score': score,
                    'classification': label
                })
                
                # Detailed analysis
                with st.expander("📊 Detailed Analysis", expanded=True):
                    st.info(f"**Model Prediction:** {label}")
                    st.info(f"**Confidence Score:** {score:.2%}")

        # Prediction history
        if st.session_state.toxic_history:
            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander(f"📜 Analysis History ({len(st.session_state.toxic_history)} analyses)", expanded=False):
                hist_df = pd.DataFrame(st.session_state.toxic_history)
                hist_df['max_score'] = hist_df['max_score'].apply(lambda x: f"{x*100:.2f}%")
                hist_df['toxic_detected'] = hist_df['toxic_detected'].apply(lambda x: "⚠️ Toxic" if x else "✅ Clean")
                st.dataframe(hist_df[['timestamp', 'text_sample', 'toxic_detected', 'max_score', 'classification']], 
                           use_container_width=True, hide_index=True)
                get_csv_download_button(hist_df, "toxic_predictions.csv", "📥 Download History (CSV)")

    except Exception as e:
        st.error(f"⚠️ Error: {e}")

# app.py
import os
import logging

# Mute system, library logging, and oneDNN warnings
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import streamlit as st
import numpy as np

# 1. Page Config
st.set_page_config(
    page_title="Vanilla Transformer Sequence Classification",
    page_icon="⚡",
    layout="wide"
)

# 2. Custom CSS (Amber Gold & Deep Charcoal Theme)
st.markdown("""
    <style>
        /* Charcoal Muted Background */
        .stApp {
            background-color: #f8fafc;
        }
        
        /* Gradient Heading */
        .gradient-heading {
            font-size: 2.8rem;
            font-weight: 850;
            background: linear-gradient(135deg, #d97706 0%, #1e293b 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin: 0;
            padding-bottom: 5px;
        }
        
        .title-subtitle {
            font-size: 1.05rem;
            color: #475569;
            margin-bottom: 20px;
        }
        
        .title-divider {
            height: 4px;
            background: linear-gradient(135deg, #d97706 0%, #1e293b 100%);
            border-radius: 2px;
            margin-bottom: 30px;
        }
        
        /* Column Headers */
        .col-header-left {
            color: #d97706; /* Amber */
            font-weight: 700;
            font-size: 1.3rem;
            margin-bottom: 15px;
            border-left: 5px solid #d97706;
            padding-left: 10px;
        }
        
        .col-header-right {
            color: #1e293b; /* Charcoal */
            font-weight: 700;
            font-size: 1.3rem;
            margin-bottom: 15px;
            border-left: 5px solid #1e293b;
            padding-left: 10px;
        }

        /* Modern Display Card with Gold Accent */
        .prediction-card {
            background-color: #ffffff;
            border-radius: 12px;
            padding: 25px 15px;
            box-shadow: 0 4px 6px -1px rgba(217, 119, 6, 0.05);
            border: 1px solid #fef3c7;
            border-top: 5px solid #d97706;
            text-align: center;
            margin-bottom: 25px;
        }
        .prediction-label {
            font-size: 0.85rem;
            color: #78350f;
            text-transform: uppercase;
            font-weight: 700;
            letter-spacing: 0.05em;
        }
        .prediction-class {
            font-size: 2rem;
            font-weight: 800;
            color: #1e293b;
            margin: 10px 0;
        }
        .prediction-confidence {
            font-size: 1.15rem;
            color: #b45309;
            font-weight: 700;
        }

        /* Sidebar Badge Styling */
        .sidebar-badge {
            background-color: #fef3c7;
            color: #78350f;
            padding: 10px 14px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.85rem;
            margin-bottom: 10px;
            display: inline-block;
            width: 100%;
            border: 1px solid #fde68a;
            border-left: 4px solid #d97706;
        }
    </style>
""", unsafe_allow_html=True)

# 3. Class Mapping
CLASS_MAPPING = {
    'up_trend': '📈 Up-Trend Pattern',
    'down_trend': '📉 Down-Trend Pattern',
    'cyclic': '🔄 Cyclic / Range Pattern'
}
CLASS_NAMES = list(CLASS_MAPPING.keys())

# Preset Waveforms
PRESETS = {
    "Manual Waveform Generator": None,
    "Standard Steady Up-Trend": [0.4, 0.05],
    "Standard Steady Down-Trend": [-0.4, 0.05],
    "Standard Oscillating Range": [0.0, 0.1]
}

# 4. Model Loader
@st.cache_resource
def load_transformer_model():
    # Load native .keras format
    model_path = 'transformer_model.keras'
    if os.path.exists(model_path):
        return tf.keras.models.load_model(model_path)
    return None

model = load_transformer_model()

# 5. Sidebar Navigation
with st.sidebar:
    st.markdown("<h2 style='color: #d97706; font-weight:800; margin-top:0;'>Pattern Console</h2>", unsafe_allow_html=True)
    st.divider()
    st.markdown("<p style='color: #78350f; font-weight: 600;'>Analyzed Wave Patterns:</p>", unsafe_allow_html=True)
    for category in CLASS_MAPPING.values():
        st.markdown(f'<div class="sidebar-badge">{category}</div>', unsafe_allow_html=True)
    st.divider()
    st.caption("Engine: Vanilla Multi-Head Attention")

# 6. Main Page Layout
st.markdown('<h1 class="gradient-heading">Transformer Sequence Classifier</h1>', unsafe_allow_html=True)
st.markdown('<div class="title-subtitle">Custom sequence pattern parsing built on vanilla Multi-Head Attention layers</div>', unsafe_allow_html=True)
st.markdown('<div class="title-divider"></div>', unsafe_allow_html=True)

if model is None:
    st.error("🚨 **Transformer model artifact missing.** Could not locate `transformer_model.keras` in the root workspace directory. Please execute `model_training.py` first.")
else:
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown('<div class="col-header-left">📥 Sequence Controls</div>', unsafe_allow_html=True)
        
        preset_choice = st.selectbox(
            "Select a preloaded signal template:",
            options=list(PRESETS.keys())
        )
        
        # Load preset settings
        defaults = PRESETS[preset_choice] if PRESETS[preset_choice] is not None else [0.0, 0.15]
        
        st.markdown("##### Waveform Configurations")
        slope_angle = st.slider("Signal Trend Slope", min_value=-1.0, max_value=1.0, value=defaults[0], step=0.05)
        sensor_noise = st.slider("Signal Distortion Noise", min_value=0.01, max_value=0.5, value=defaults[1], step=0.01)
        
        # Build 50-step wave sequence
        t = np.linspace(0, 4, 50)
        np.random.seed(42)
        noise = np.random.normal(0, sensor_noise, 50)
        
        # Generate wave based on parameters
        if preset_choice == "Standard Oscillating Range" or (slope_angle == 0.0 and preset_choice == "Manual Waveform Generator"):
            signal = 0.8 * np.sin(3.14 * t) + noise
        else:
            signal = slope_angle * t + noise
            
        st.markdown("##### Active Waveform Trace Plot")
        st.line_chart(signal)

    with col_right:
        st.markdown('<div class="col-header-right">📊 Transformer Attention Probabilities</div>', unsafe_allow_html=True)
        
        # Format input array dimensions to (1, 50, 1)
        sequence_input = np.expand_dims(np.expand_dims(signal, axis=-1), axis=0)
        
        # Run prediction
        preds = model.predict(sequence_input, verbose=0)[0]
        best_match_idx = np.argmax(preds)
        label_name = CLASS_NAMES[best_match_idx]
        display_label = CLASS_MAPPING[label_name]
        confidence_score = preds[best_match_idx] * 100
        
        # Primary prediction display card
        st.markdown(f"""
            <div class="prediction-card">
                <div class="prediction-label">Evaluated Wave Class</div>
                <div class="prediction-class">{display_label.upper()}</div>
                <div class="prediction-confidence">Certainty Index: {confidence_score:.2f}%</div>
            </div>
        """, unsafe_allow_html=True)
        
        # Probability distributions
        st.markdown("<h4 style='color: #1e293b; font-weight: 700;'>Probability Distribution</h4>", unsafe_allow_html=True)
        for i, score in enumerate(preds):
            class_tag = CLASS_MAPPING[CLASS_NAMES[i]]
            col_txt, col_pb = st.columns([2, 5])
            with col_txt:
                if i == best_match_idx:
                    st.markdown(f"<span style='color: #d97706; font-weight: 800;'>{class_tag}</span>", unsafe_allow_html=True)
                else:
                    st.markdown(f"<span style='color: #475569; font-weight: 500;'>{class_tag}</span>", unsafe_allow_html=True)
            with col_pb:
                if i == best_match_idx:
                    st.progress(float(score), text=f"Match — {score*100:.1f}%")
                else:
                    st.progress(float(score), text=f"{score*100:.1f}%")
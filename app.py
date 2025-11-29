import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
import matplotlib.pyplot as plt

# -----------------------------
# CONFIG
# -----------------------------
MODEL_PATH = "pneumonia_cnn_model.h5"   # change if needed
IMG_SIZE = (150, 150)                   # must match your training resolution
LAST_CONV_LAYER_NAME = "conv2d_4"       # change to your last conv layer name

# -----------------------------
# MODEL LOADING
# -----------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

# -----------------------------
# IMAGE PREPROCESSING
# -----------------------------
def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Convert PIL image to model input:
    - Grayscale (1 channel)
    - resized to IMG_SIZE
    - scaled to [0, 1]
    - shape (1, H, W, 1)
    """
    img = image.convert("L")                 # model trained on 1-channel images
    img = img.resize(IMG_SIZE)
    img_array = np.array(img).astype("float32") / 255.0  # (H, W)

    # add channel dimension -> (H, W, 1)
    if img_array.ndim == 2:
        img_array = np.expand_dims(img_array, axis=-1)

    # add batch dimension -> (1, H, W, 1)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def predict_pneumonia_prob(model, img_array: np.ndarray):
    """
    Run model prediction and return:
      - p_pneu  = P(Pneumonia)
      - p_norm  = P(Normal)

    NOTE: In your training:
        0 = Pneumonia
        1 = Normal
    With sigmoid output, the model predicts P(y=1 | x) = P(Normal).
    """
    preds = model.predict(img_array, verbose=0)
    p_normal = float(preds[0][0])       # model output = P(Normal)
    p_pneu = 1.0 - p_normal             # so P(Pneumonia) = 1 - P(Normal)
    return p_pneu, p_normal

# -----------------------------
# FUZZY LOGIC HELPERS
# -----------------------------
def triangle(x, a, b, c):
    """
    Triangular membership function.
    a, b, c: points where membership is 0, 1, 0 respectively.
    """
    if x <= a or x >= c:
        return 0.0
    elif x == b:
        return 1.0
    elif x < b:
        return (x - a) / (b - a)
    else:
        return (c - x) / (c - b)

def mf_p_low(p):
    # high around 0.0–0.2, fades by 0.4
    return triangle(p, 0.0, 0.15, 0.4)

def mf_p_med(p):
    # peak around 0.5
    return triangle(p, 0.2, 0.5, 0.8)

def mf_p_high(p):
    # peak around 0.85
    return triangle(p, 0.5, 0.85, 1.0)

def mf_spo2_low(spo2):
    # spo2 low around 80–90, fades by 95
    # domain is 80–100
    return triangle(spo2, 80, 88, 95)

def mf_spo2_normal(spo2):
    # normal around 95–100
    return triangle(spo2, 90, 97, 100)

def fuzzy_risk(p_pneu: float, spo2: float):
    """
    Simple fuzzy inference:
    Inputs:
      p_pneu in [0, 1]  (P(Pneumonia))
      spo2 in [80, 100]
    Output:
      risk_score in [0, 1], risk_label, explanations (list of rules that fired)
    """

    # Fuzzify inputs
    p_low = mf_p_low(p_pneu)
    p_med = mf_p_med(p_pneu)
    p_high = mf_p_high(p_pneu)

    spo2_low = mf_spo2_low(spo2)
    spo2_normal = mf_spo2_normal(spo2)

    # Risk "crisp" representatives
    RISK_LOW = 0.2
    RISK_MED = 0.5
    RISK_HIGH = 0.8
    RISK_VHIGH = 0.95

    # Rule base
    # Each rule: (description, risk_value, firing_strength)
    rules = []

    # R1: IF p is LOW AND spo2 is NORMAL -> risk LOW
    strength = min(p_low, spo2_normal)
    if strength > 0:
        rules.append((
            "Low model P(Pneumonia) AND normal SpO₂ → Low risk",
            RISK_LOW,
            strength
        ))

    # R2: IF p is MED AND spo2 is NORMAL -> risk MED
    strength = min(p_med, spo2_normal)
    if strength > 0:
        rules.append((
            "Medium model P(Pneumonia) AND normal SpO₂ → Medium risk",
            RISK_MED,
            strength
        ))

    # R3: IF p is HIGH AND spo2 is NORMAL -> risk HIGH
    strength = min(p_high, spo2_normal)
    if strength > 0:
        rules.append((
            "High model P(Pneumonia) AND normal SpO₂ → High risk",
            RISK_HIGH,
            strength
        ))

    # R4: IF p is MED AND spo2 is LOW -> risk HIGH
    strength = min(p_med, spo2_low)
    if strength > 0:
        rules.append((
            "Medium model P(Pneumonia) AND low SpO₂ → High risk",
            RISK_HIGH,
            strength
        ))

    # R5: IF p is HIGH AND spo2 is LOW -> risk VERY HIGH
    strength = min(p_high, spo2_low)
    if strength > 0:
        rules.append((
            "High model P(Pneumonia) AND low SpO₂ → Very high risk",
            RISK_VHIGH,
            strength
        ))

    if not rules:
        # fallback: no rule fired
        risk_score = p_pneu
        explanations = ["No fuzzy rules fired; risk falls back to P(Pneumonia)."]
    else:
        # Defuzzification via weighted average
        num = sum(risk_value * strength for _, risk_value, strength in rules)
        den = sum(strength for _, _, strength in rules)
        risk_score = num / (den + 1e-8)
        explanations = [desc for (desc, _, strength) in rules if strength > 0.01]

    # Map risk_score to human-readable label
    if risk_score < 0.33:
        risk_label = "Low"
    elif risk_score < 0.66:
        risk_label = "Medium"
    elif risk_score < 0.85:
        risk_label = "High"
    else:
        risk_label = "Very High"

    return risk_score, risk_label, explanations

# -----------------------------
# GRAD-CAM
# -----------------------------
def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    """
    img_array: (1, H, W, C) preprocessed for the model
    """
    last_conv_layer = model.get_layer(last_conv_layer_name)

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [last_conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        # model output is P(Normal); we want saliency for Pneumonia = 1 - P(Normal)
        loss = 1.0 - predictions[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()

def overlay_heatmap_on_image(original_image: Image.Image,
                             heatmap: np.ndarray,
                             alpha: float = 0.4) -> Image.Image:
    """
    Resize heatmap to image, apply jet colormap and blend.
    """
    # Resize heatmap to image size
    heatmap_img = Image.fromarray(np.uint8(255 * heatmap))
    heatmap_img = heatmap_img.resize(original_image.size)
    heatmap_array = np.array(heatmap_img)

    cmap = plt.get_cmap("jet")
    colored_heatmap = cmap(heatmap_array / 255.0)  # RGBA
    colored_heatmap = np.uint8(255 * colored_heatmap[..., :3])

    colored_heatmap_img = Image.fromarray(colored_heatmap)
    blended = Image.blend(original_image.convert("RGB"),
                          colored_heatmap_img,
                          alpha)
    return blended

# -----------------------------
# STREAMLIT UI
# -----------------------------
def main():
    st.set_page_config(
        page_title="Pneumonia Detection – CNN + Fuzzy Logic (Demo)",
        layout="wide"
    )

    st.title("Pneumonia Detection with CNN + Fuzzy Logic")
    st.markdown(
        """
        **Educational demo only – not for clinical use.**  
        This app combines a trained CNN for chest X-ray classification
        with a fuzzy-logic layer to produce a risk score and explanation.

        Training label encoding: **0 = Pneumonia, 1 = Normal**.
        """
    )

    model = load_model()

    # Sidebar inputs
    st.sidebar.header("Patient Info (for fuzzy logic)")
    spo2 = st.sidebar.slider("SpO₂ (%)", min_value=80, max_value=100, value=96)
    show_gradcam = st.sidebar.checkbox("Show Grad-CAM heatmap", value=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"Model path: `{MODEL_PATH}`")

    # File uploader
    uploaded_file = st.file_uploader(
        "Upload a chest X-ray image (JPEG/PNG)",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)

        # Show original image
        st.subheader("Uploaded X-ray")
        st.image(image, caption="Input image", use_column_width=True)

        # Preprocess and predict
        img_array = preprocess_image(image)
        p_pneu, p_normal = predict_pneumonia_prob(model, img_array)

        # Fuzzy inference
        risk_score, risk_label, explanations = fuzzy_risk(p_pneu, spo2)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Model Output")
            st.metric("P(Pneumonia) (CNN)", f"{p_pneu:.3f}")
            st.metric("P(Normal) (CNN)", f"{p_normal:.3f}")
            st.write(f"SpO₂ (input to fuzzy logic): **{spo2}%**")

        with col2:
            st.subheader("Fuzzy Risk Assessment")
            st.metric(
                label="Fuzzy risk score",
                value=f"{risk_score:.3f}",
                delta=risk_label
            )
            st.write(f"Risk category: **{risk_label}**")

        # Show Grad-CAM
        if show_gradcam:
            st.subheader("Grad-CAM (model attention for Pneumonia)")
            try:
                heatmap = make_gradcam_heatmap(
                    img_array, model, LAST_CONV_LAYER_NAME
                )
                cam_image = overlay_heatmap_on_image(image, heatmap, alpha=0.4)
                st.image(cam_image, caption="Grad-CAM heatmap overlay",
                         use_column_width=True)
            except Exception as e:
                st.warning(
                    f"Could not generate Grad-CAM. "
                    f"Check LAST_CONV_LAYER_NAME. Error: {e}"
                )

        # Explain fuzzy rules
        st.subheader("Reasoning (fuzzy rules that fired)")
        if explanations:
            for ex in explanations:
                st.write(f"- {ex}")
        else:
            st.write("No rules fired – falling back to P(Pneumonia).")

    else:
        st.info("Please upload a chest X-ray image to begin.")

if __name__ == "__main__":
    main()


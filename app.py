import html
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

APP_DIR = Path(__file__).parent
MODEL_NAME = "model_mobilenet.keras"
DEFAULT_SIZE = (224, 224)
GRID_LIMIT = 12

st.set_page_config(page_title="Casting Defect Inspector", page_icon="\U0001F50D", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1180px;}
footer {visibility: hidden;}
.hero {background: linear-gradient(100deg, #24262B 0%, #3b5a8a 100%); border-radius: 16px;
       padding: 28px 34px; margin-bottom: 1.4rem;}
.hero .title {color: #fff; font-size: 2.1rem; font-weight: 800; line-height: 1.15; margin-bottom: 6px;}
.hero .subtitle {color: #d5deec; font-size: 1.02rem;}
.hero .tag {display: inline-block; background: rgba(255,255,255,.15); color: #fff; border-radius: 999px;
            padding: 3px 13px; font-size: .8rem; margin: 14px 8px 0 0;}
.verdict {border-radius: 14px; padding: 22px 26px; margin-bottom: 14px;}
.verdict .label {font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; opacity: .85;}
.verdict .value {font-size: 2.3rem; font-weight: 800; line-height: 1.15;}
.verdict .sub {margin-top: 6px; font-size: 1rem;}
.v-ok {background: #e8f5ec; border: 1.5px solid #2e9e5b; color: #14663a;}
.v-bad {background: #fdecea; border: 1.5px solid #d64545; color: #8f1d1d;}
.bar {position: relative; height: 14px; border-radius: 8px; background: #e6e9ee; margin: 12px 0 6px;}
.bar .fill {height: 100%; border-radius: 8px;}
.bar .mark {position: absolute; top: -5px; width: 3px; height: 24px; background: #24262B; border-radius: 2px;}
.barlabels {display: flex; justify-content: space-between; font-size: .78rem; color: #6b7280;}
.badge {display: inline-block; padding: 3px 12px; border-radius: 999px; font-weight: 700; font-size: .85rem;}
.b-ok {background: #e8f5ec; color: #14663a; border: 1px solid #2e9e5b;}
.b-bad {background: #fdecea; color: #8f1d1d; border: 1px solid #d64545;}
.fname {font-size: .82rem; color: #6b7280; margin: 6px 0 2px; word-break: break-all;}
</style>
""", unsafe_allow_html=True)


# Compatibility for .keras models saved with a serialization format that includes
# quantization_config=None on Dense layers.
dense_init = tf.keras.layers.Dense.__init__

def compat_dense_init(self, *args, **kwargs):
    kwargs.pop("quantization_config", None)
    dense_init(self, *args, **kwargs)

tf.keras.layers.Dense.__init__ = compat_dense_init


# ---------------- model ----------------
def resolve_model_path():
    env = os.environ.get("MODEL_PATH")
    for candidate in [Path(env) if env else None, APP_DIR / MODEL_NAME, Path.cwd() / MODEL_NAME]:
        if candidate is not None and candidate.exists():
            return candidate
    return None


@st.cache_resource(show_spinner="Loading the MobileNet model...")
def load_model(path):
    model = tf.keras.models.load_model(path)
    shape = model.input_shape
    h, w = (int(shape[1]), int(shape[2])) if shape and shape[1] and shape[2] else DEFAULT_SIZE[::-1]
    model.predict(np.zeros((1, h, w, 3), dtype="float32"), verbose=0)      # warm-up so the first upload is fast
    return model


def preprocess(img, size):
    # Same preprocessing as training: RGB, TensorFlow bilinear resize, pixels scaled to 0-1.
    # TensorFlow's resize is used (not Pillow's) because the model is sensitive to how the image is resampled.
    rgb = np.asarray(img.convert("RGB"), dtype="float32")
    return tf.image.resize(rgb, (size[1], size[0])).numpy() / 255.0


def predict(model, images, size):
    batch = np.stack([preprocess(img, size) for img in images])
    return model.predict(batch, verbose=0).ravel()          # probability that the part is defective


# ---------------- small HTML helpers ----------------
def verdict_card(is_bad, confidence):
    css, text = ("v-bad", "DEFECTIVE") if is_bad else ("v-ok", "OK")
    sub = "A defect was detected. Set this part aside for inspection." if is_bad else "No defect detected."
    return (f'<div class="verdict {css}"><div class="label">Inspection result</div>'
            f'<div class="value">{text}</div><div class="sub">{sub} Confidence {confidence:.1%}.</div></div>')


def probability_bar(p, threshold, is_bad):
    color = "#d64545" if is_bad else "#2e9e5b"
    return (f'<div class="bar"><div class="fill" style="width:{p * 100:.1f}%;background:{color}"></div>'
            f'<div class="mark" style="left:calc({threshold * 100:.1f}% - 1px)"></div></div>'
            f'<div class="barlabels"><span>0% (OK)</span><span>threshold {threshold:.0%}</span>'
            f'<span>(Defective) 100%</span></div>')


def badge(is_bad):
    return '<span class="badge b-bad">DEFECTIVE</span>' if is_bad else '<span class="badge b-ok">OK</span>'


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    threshold = st.slider(
        "Decision threshold", 0.05, 0.95, 0.50, 0.05,
        help="A part is called Defective when its defect probability is at or above this value. "
             "0.50 is the setting the model was evaluated with.")
    st.caption("Lower values catch more defects but raise more false alarms. Higher values do the opposite.")
    st.divider()
    st.subheader("How it works")
    st.markdown("1. Upload a casting image  \n2. The image is resized and scaled  \n"
                "3. MobileNet estimates the defect probability  \n4. The result is shown as Defective or OK")
    st.divider()
    model_status = st.empty()
    st.caption("Capstone project, ECIS 690. A research prototype, not a certified inspection system.")

# ---------------- header ----------------
st.markdown("""
<div class="hero">
  <div class="title">Casting Defect Inspector</div>
  <div class="subtitle">Upload a photo of a metal casting and get an instant Defective / OK result.</div>
  <span class="tag">MobileNetV2</span><span class="tag">Binary classifier</span><span class="tag">224 x 224 input</span>
</div>
""", unsafe_allow_html=True)

# ---------------- load the model ----------------
model_path = resolve_model_path()
if model_path is None:
    st.warning(f"{MODEL_NAME} was not found next to app.py. Copy it into the app folder, or upload it here.")
    uploaded_model = st.file_uploader("Model file (.keras)", type=["keras"], key="model_upload")
    if uploaded_model is None:
        st.stop()
    model_path = Path(tempfile.gettempdir()) / f"uploaded_{uploaded_model.size}_{uploaded_model.name}"
    if not model_path.exists():
        model_path.write_bytes(uploaded_model.getbuffer())

try:
    model = load_model(str(model_path))
except Exception as exc:
    st.error("The model file could not be loaded. It was saved with Keras 3, so TensorFlow 2.16 or newer is required.")
    st.code(str(exc))
    st.stop()

shape = model.input_shape
input_size = (int(shape[2]), int(shape[1])) if shape and shape[1] and shape[2] else DEFAULT_SIZE
model_status.success(f"Model loaded: {model_path.name}")

# ---------------- upload ----------------
st.subheader("1. Upload casting image(s)")
files = st.file_uploader("Drag and drop images here, or click to browse", type=["jpg", "jpeg", "png"],
                         accept_multiple_files=True, label_visibility="collapsed")
st.caption("Best results with top-view photos of the same kind of part the model was trained on "
           "(submersible pump impellers). JPG or PNG; you can upload several images at once.")

if not files:
    st.info("No image yet. Upload one or more casting images to see the inspection result.")
    st.stop()

names, images = [], []
for f in files:
    try:
        img = Image.open(f)
        img.load()
        names.append(f.name)
        images.append(img)
    except (UnidentifiedImageError, OSError):
        st.warning(f"Skipped {f.name}: not a readable image.")
if not images:
    st.stop()

start = time.perf_counter()
with st.spinner("Inspecting..."):
    probs = predict(model, images, input_size)
elapsed_ms = (time.perf_counter() - start) * 1000
is_bad = probs >= threshold
confidence = np.where(is_bad, probs, 1 - probs)

# ---------------- results ----------------
st.subheader("2. Inspection result")
if len(images) == 1:
    left, right = st.columns([1, 1], gap="large")
    with left:
        with st.container(border=True):
            st.image(images[0])
            st.markdown(f'<div class="fname">{html.escape(names[0])} &middot; {images[0].width} x {images[0].height} px</div>',
                        unsafe_allow_html=True)
    with right:
        st.markdown(verdict_card(bool(is_bad[0]), float(confidence[0])), unsafe_allow_html=True)
        st.markdown("**Defect probability**")
        st.markdown(probability_bar(float(probs[0]), threshold, bool(is_bad[0])), unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("Defect probability", f"{probs[0]:.1%}")
        m2.metric("Confidence", f"{confidence[0]:.1%}")
        m3.metric("Inference time", f"{elapsed_ms:.0f} ms")
else:
    n_bad = int(is_bad.sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Images inspected", len(images))
    c2.metric("Defective", n_bad)
    c3.metric("OK", len(images) - n_bad)
    c4.metric("Defect rate", f"{n_bad / len(images):.0%}")

    cols = st.columns(4)
    for i in range(min(len(images), GRID_LIMIT)):
        with cols[i % 4].container(border=True):
            st.image(images[i])
            st.markdown(badge(bool(is_bad[i])) + f' <span class="fname">{probs[i]:.1%}</span>', unsafe_allow_html=True)
            st.markdown(f'<div class="fname">{html.escape(names[i])}</div>', unsafe_allow_html=True)
    if len(images) > GRID_LIMIT:
        st.caption(f"Showing the first {GRID_LIMIT} images; all {len(images)} are in the table below.")

    st.subheader("Results table")
    table = pd.DataFrame({
        "File": names,
        "Verdict": np.where(is_bad, "Defective", "OK"),
        "Defect probability (%)": (probs * 100).round(2),
        "Confidence (%)": (confidence * 100).round(2),
    })
    st.dataframe(table, hide_index=True)
    st.download_button("Download results (CSV)", table.to_csv(index=False).encode("utf-8"),
                       file_name="casting_inspection_results.csv", mime="text/csv")

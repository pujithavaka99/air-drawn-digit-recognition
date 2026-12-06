import base64
import io
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

st.set_page_config(page_title="Air-Drawn Digit Recognition", page_icon="✍️", layout="wide")

MODEL_PATH = Path(__file__).parent / "trained_model.pkl"
COMPONENT_DIR = Path(__file__).parent / "air_draw_component"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

air_draw_component = components.declare_component(
    "air_draw_component",
    path=str(COMPONENT_DIR),
)

def prepare_features(data_url):
    encoded = data_url.split(",", 1)[1]
    raw = base64.b64decode(encoded)
    image = Image.open(io.BytesIO(raw)).convert("L")
    arr = np.array(image, dtype=np.uint8)
    binary = np.where(arr > 20, 255, 0).astype(np.uint8)
    ys, xs = np.where(binary > 0)
    if len(xs) == 0:
        return None, None
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    digit = binary[y0:y1, x0:x1]
    h, w = digit.shape
    side = max(h, w)
    square = np.zeros((side, side), dtype=np.uint8)
    ox, oy = (side - w) // 2, (side - h) // 2
    square[oy:oy+h, ox:ox+w] = digit
    small = Image.fromarray(square).resize((28, 28), Image.Resampling.BOX)
    image28 = np.array(small, dtype=np.uint8)
    mass = image28.sum()
    if mass:
        yy, xx = np.indices(image28.shape)
        cx = (xx * image28).sum() / mass
        cy = (yy * image28).sum() / mass
        dx, dy = int(round(13.5-cx)), int(round(13.5-cy))
        shifted = np.zeros_like(image28)
        sx0, sy0 = max(0, dx), max(0, dy)
        sx1, sy1 = min(28, 28+dx), min(28, 28+dy)
        srcx0, srcy0 = max(0, -dx), max(0, -dy)
        srcx1, srcy1 = srcx0 + (sx1-sx0), srcy0 + (sy1-sy0)
        shifted[sy0:sy1, sx0:sx1] = image28[srcy0:srcy1, srcx0:srcx1]
        image28 = shifted
    return image28.astype(np.float32).reshape(1, 784) / 255.0, image28

st.title("✍️ Air-Drawn Digit Recognition")
st.write("Draw a digit from **0 to 9** in the air using your index finger. Your browser tracks your hand and your trained K-Nearest Neighbors model predicts the digit.")

try:
    model = load_model()
    st.success(f"Trained model loaded · {len(model.classes_)} digit classes · {model.n_features_in_} input features")
except Exception as exc:
    st.error("The trained model could not be loaded. Check that trained_model.pkl is available.")
    st.exception(exc)
    st.stop()

st.markdown("### Live air-drawing camera")
st.caption("Click Start camera, allow access, then pinch your thumb and index finger together to draw. Release to predict. Show an open palm to clear.")
result = air_draw_component(key="air-draw-browser-component", default=None)

if isinstance(result, dict) and result.get("image"):
    try:
        features, processed = prepare_features(result["image"])
        if features is None:
            st.warning("No drawing found. Draw a digit inside the yellow box and release your pinch.")
        else:
            prediction = model.predict(features)[0]
            confidence = float(np.max(model.predict_proba(features)) * 100) if hasattr(model, "predict_proba") else None
            col1, col2 = st.columns(2)
            col1.metric("Predicted digit", str(prediction))
            if confidence is not None:
                col2.metric("Model confidence", f"{confidence:.1f}%")
            st.image(processed, caption="28 × 28 image sent to the KNN model", width=160, clamp=True)
    except Exception as exc:
        st.error("Could not process the drawing.")
        st.exception(exc)

with st.expander("How to use"):
    st.markdown("1. Click **Start camera** and allow webcam access.\n2. Keep your hand visible.\n3. Touch your thumb and index finger together.\n4. Move your index finger to draw inside the yellow box.\n5. Release the pinch to recognize the digit.\n6. Hold an open palm briefly to clear the canvas.")
st.caption("Browser camera + MediaPipe Hands + Python + trained KNN model")

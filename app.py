"""Upload a photo, get the vehicle type."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image

from vehicle import features, probabilities

HERE = Path(__file__).parent

st.set_page_config(page_title='Vehicle classifier', page_icon='🚗')


@st.cache_resource
def load():
    session = ort.InferenceSession(str(HERE / 'model' / 'mobilenetv2.onnx'), providers=['CPUExecutionProvider'])
    head = dict(np.load(HERE / 'model' / 'head.npz'))
    meta = json.loads((HERE / 'model' / 'meta.json').read_text())
    return session, head, meta


session, head, meta = load()
classes = [name.capitalize() for name in meta['classes']]

st.title('Vehicle classifier')
st.write(f"Tells apart: {', '.join(classes).lower()}. Upload a photo or try a sample.")

upload = st.file_uploader('Photo', type=['jpg', 'jpeg', 'png', 'webp'])
samples = {'Sample 1': 'test1.jpg', 'Sample 2': 'test2.jpeg'}
choice = st.radio('Or try a sample', ['None', *samples], horizontal=True)
source = upload or (HERE / samples[choice] if choice in samples else None)

if source is not None:
    try:
        image = Image.open(source)
        scores = probabilities(head, features(session, image))
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error('That file could not be read as an image.')
    else:
        best = int(scores.argmax())
        st.image(image, width=420)
        st.subheader(f'{classes[best]} ({scores[best]:.0%} confident)')
        for i in np.argsort(scores)[::-1]:
            st.progress(float(scores[i]), text=f'{classes[i]}  {scores[i]:.1%}')
        st.caption('It always picks one of the six classes, even for a photo of something else.')

st.divider()
st.caption(
    f"A pretrained MobileNetV2 with a small layer trained on {meta['train_images']:,} of my images; "
    f"{meta['test_accuracy']:.1%} correct on {meta['test_images']} images held back from training."
)

"""Vehicle classifier: pick a sample or upload a photo."""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import streamlit as st
from PIL import Image, ImageOps

from vehicle import features, probabilities

HERE = Path(__file__).parent
ICONS = {'aircraft': '✈️', 'boat': '⛵', 'bus': '🚌', 'car': '🚗', 'motorcycle': '🏍️', 'truck': '🚚'}
KINDS = {'.jpg', '.jpeg', '.png', '.webp'}

st.set_page_config(page_title='Vehicle classifier', page_icon='🚘', layout='wide')

# All HTML below is built from this file's own text, never from anything a visitor sends
st.markdown('''
<style>
  .block-container { max-width: 1120px; padding-top: 2.4rem; padding-bottom: 3rem; }
  header[data-testid="stHeader"] { background: transparent; }
  .hero h1 { font-size: clamp(2rem, 5vw, 3.2rem); font-weight: 800; letter-spacing: -.03em; line-height: 1.1; padding: 0; margin: 0;
             background: linear-gradient(92deg, #fde68a, #f59e0b 45%, #fb7185); -webkit-background-clip: text; background-clip: text; color: transparent; }
  .hero p { color: #a1a1aa; font-size: 1.05rem; margin: .5rem 0 1rem; }
  .chips { display: flex; flex-wrap: wrap; gap: .5rem; margin-bottom: 1.6rem; }
  .chips span { border: 1px solid #2a2f3a; background: #171a21; border-radius: 999px; padding: .3rem .85rem; font-size: .9rem; }
  .step { font-size: .78rem; letter-spacing: .14em; text-transform: uppercase; color: #fbbf24; margin: 0 0 .6rem; font-weight: 700; }
  .verdict { display: flex; align-items: center; gap: 1rem; padding: 1.1rem 1.3rem; margin: .2rem 0 1rem; border-radius: 18px;
             background: linear-gradient(135deg, rgba(251,191,36,.16), rgba(251,113,133,.10)); border: 1px solid rgba(251,191,36,.35);
             animation: rise .45s cubic-bezier(.2,.8,.2,1) both; }
  .verdict .icon { font-size: 2.8rem; line-height: 1; }
  .verdict .name { font-size: 1.9rem; font-weight: 800; letter-spacing: -.02em; }
  .verdict .sure { color: #a1a1aa; font-size: .95rem; }
  .row { display: grid; grid-template-columns: 8.2rem 1fr 3.4rem; align-items: center; gap: .8rem; margin: .5rem 0; font-size: .95rem; }
  .track { height: .6rem; border-radius: 99px; background: #232833; overflow: hidden; }
  .fill { height: 100%; border-radius: 99px; background: #52525b; transform-origin: left; animation: grow .7s cubic-bezier(.2,.8,.2,1) both; }
  .row.top { font-weight: 700; }
  .row.top .fill { background: linear-gradient(90deg, #fbbf24, #fb7185); }
  .pct { text-align: right; font-variant-numeric: tabular-nums; color: #a1a1aa; }
  .note { color: #8b8b95; font-size: .85rem; margin-top: 1rem; }
  [data-testid="stImage"] img { border-radius: 14px; }
  .st-key-gallery [data-testid="stHorizontalBlock"] { flex-wrap: nowrap; gap: .6rem; }
  .st-key-gallery [data-testid="stColumn"] { min-width: 0 !important; flex: 1 1 0 !important; }
  .st-key-gallery button { border-radius: 10px; min-height: 2.1rem; }
  .st-key-gallery [data-testid="stElementToolbar"] { display: none; }
  .mini { display: none; }
  @media (max-width: 640px) {
    .mini { display: flex; position: fixed; left: 12px; right: 12px; bottom: 12px; z-index: 1000; justify-content: space-between; gap: 1rem;
            padding: .75rem 1.1rem; border-radius: 14px; background: #1d212b; border: 1px solid rgba(251,191,36,.55); font-weight: 700;
            box-shadow: 0 10px 30px rgba(0,0,0,.5); animation: rise .35s cubic-bezier(.2,.8,.2,1) both; }
    .block-container { padding-bottom: 6rem; }
  }
  @keyframes rise { from { opacity: 0; transform: translateY(10px); } }
  @keyframes grow { from { transform: scaleX(0); } }
  @media (prefers-reduced-motion: reduce) { .verdict, .fill { animation: none; } }
</style>
''', unsafe_allow_html=True)


@st.cache_resource
def load():
    session = ort.InferenceSession(str(HERE / 'model' / 'mobilenetv2.onnx'), providers=['CPUExecutionProvider'])
    head = dict(np.load(HERE / 'model' / 'head.npz'))
    meta = json.loads((HERE / 'model' / 'meta.json').read_text())
    return session, head, meta


@st.cache_data
def samples():
    return [p for p in sorted((HERE / 'samples').glob('*')) if p.suffix.lower() in KINDS]


@st.cache_data
def thumbnail(path):
    with Image.open(path) as image:
        return ImageOps.fit(image.convert('RGB'), (360, 270))


session, head, meta = load()
gallery = samples()
st.session_state.setdefault('sample', 0)
st.session_state.setdefault('use_upload', False)


def pick(index):
    st.session_state.sample = index
    st.session_state.use_upload = False


def uploaded():
    st.session_state.use_upload = st.session_state.photo is not None


chips = ''.join(f'<span>{ICONS[c]} {c.capitalize()}</span>' for c in meta['classes'])
st.markdown(f'<div class="hero"><h1>What vehicle is this?</h1><p>Show it a photo and it answers in under a second.</p></div>'
            f'<div class="chips">{chips}</div>', unsafe_allow_html=True)

left, right = st.columns([1.05, 1], gap='large')

with left:
    st.markdown('<p class="step">1 · Pick a sample</p>', unsafe_allow_html=True)
    with st.container(key='gallery'):
        for start in range(0, len(gallery), 4):
            for offset, column in enumerate(st.columns(4)):
                index = start + offset
                if index < len(gallery):
                    with column:
                        st.image(thumbnail(gallery[index]), width='stretch')
                        chosen = index == st.session_state.sample and not st.session_state.use_upload
                        st.button('Selected' if chosen else 'Try', key=f'sample{index}', on_click=pick, args=(index,),
                                  type='primary' if chosen else 'secondary', width='stretch')
    st.markdown('<p class="step" style="margin-top:1.4rem">Or upload your own</p>', unsafe_allow_html=True)
    st.file_uploader('Upload a photo', type=['jpg', 'jpeg', 'png', 'webp'], key='photo', on_change=uploaded, label_visibility='collapsed')

with right:
    st.markdown('<p class="step">2 · The answer</p>', unsafe_allow_html=True)
    source = st.session_state.photo if st.session_state.use_upload else gallery[st.session_state.sample]
    try:
        with Image.open(source) as opened:
            image = ImageOps.exif_transpose(opened).convert('RGB')
        scores = probabilities(head, features(session, image))
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error('That file could not be read as a photo. Try a JPG or PNG.')
    else:
        order = np.argsort(scores)[::-1]
        best = meta['classes'][order[0]]
        sure = scores[order[0]]
        mood = 'Very sure' if sure >= .9 else 'Fairly sure' if sure >= .6 else 'Not sure, this is a best guess'
        st.markdown(f'<div class="verdict"><div class="icon">{ICONS[best]}</div><div><div class="name">{best.capitalize()}</div>'
                    f'<div class="sure">{mood} · {sure:.0%}</div></div></div>'
                    f'<div class="mini" role="status"><span>{ICONS[best]} {best.capitalize()}</span><span>{sure:.0%} sure</span></div>', unsafe_allow_html=True)
        st.image(ImageOps.contain(image, (900, 600)), width='stretch')
        rows = ''.join(
            f'<div class="row{" top" if rank == 0 else ""}"><span>{ICONS[meta["classes"][i]]} {meta["classes"][i].capitalize()}</span>'
            f'<div class="track"><div class="fill" style="width:{scores[i] * 100:.1f}%"></div></div>'
            f'<span class="pct">{scores[i]:.0%}</span></div>'
            for rank, i in enumerate(order))
        st.markdown(rows + '<p class="note">It always picks one of the six, even for a photo of something else.</p>', unsafe_allow_html=True)

with st.expander('How it works, and how often it is right'):
    st.write(f"A pretrained MobileNetV2 looks at the photo; a small layer trained on {meta['train_images']:,} vehicle photos "
             f"decides which of the six it is. On {meta['test_images']} photos held back from training it was right "
             f"**{meta['test_accuracy']:.1%}** of the time.")
    st.table({'Vehicle': [c.capitalize() for c in meta['classes']],
              'Correct on held-back photos': [f"{meta['per_class'][c]:.0%}" for c in meta['classes']]})
    st.markdown('[Code and training notebook on GitHub](https://github.com/kunalm01/Vehicle-Classification)')

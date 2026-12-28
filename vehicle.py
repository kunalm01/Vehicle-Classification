"""Shared by train.py and app.py, so training and the app see images the same way."""
import numpy as np
from PIL import Image, ImageOps

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def prepare(image):
    """A photo as the 1x3x224x224 array MobileNetV2 expects."""
    image = ImageOps.exif_transpose(image).convert('RGB')
    image = ImageOps.fit(image, (224, 224), Image.BILINEAR)
    pixels = (np.asarray(image, dtype=np.float32) / 255 - MEAN) / STD
    return pixels.transpose(2, 0, 1)[None]


def features(session, image):
    """What the pretrained network sees in the photo."""
    return session.run(None, {session.get_inputs()[0].name: prepare(image)})[0].reshape(-1)


def probabilities(head, x):
    """The small classifier on top: one probability for each vehicle class."""
    z = ((x - head['mean']) / head['std']) @ head['weights'] + head['bias']
    z = z - z.max(axis=-1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(axis=-1, keepdims=True)

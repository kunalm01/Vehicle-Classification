"""Train the app's classifier: a pretrained MobileNetV2, unchanged, plus a small softmax layer.

    python train.py data mobilenetv2.onnx

`data` holds one folder of images per class. Writes model/.
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from vehicle import features, probabilities

data, backbone = Path(sys.argv[1]), sys.argv[2]
classes = sorted(p.name for p in data.iterdir() if p.is_dir())
session = ort.InferenceSession(backbone, providers=['CPUExecutionProvider'])

X, y, skipped = [], [], 0
for label, name in enumerate(classes):
    for path in sorted((data / name).iterdir()):
        try:
            with Image.open(path) as image:
                X.append(features(session, image))
            y.append(label)
        except (OSError, ValueError):
            skipped += 1
    print(f'{name}: {y.count(label)} images', flush=True)
X, y = np.array(X, dtype=np.float32), np.array(y)

# Keep 20% of every class aside; it is never used for training
rng = np.random.default_rng(42)
test = np.zeros(len(y), dtype=bool)
for label in range(len(classes)):
    rows = rng.permutation(np.flatnonzero(y == label))
    test[rows[:len(rows) // 5]] = True

mean, std = X[~test].mean(0), X[~test].std(0) + 1e-6
train_x, train_y = (X[~test] - mean) / std, np.eye(len(classes), dtype=np.float32)[y[~test]]
weights = np.zeros((X.shape[1], len(classes)), dtype=np.float32)
bias = np.zeros(len(classes), dtype=np.float32)
moments = [np.zeros_like(weights), np.zeros_like(weights), np.zeros_like(bias), np.zeros_like(bias)]
for step in range(1, 401):
    z = train_x @ weights + bias
    z -= z.max(1, keepdims=True)
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    error = (p - train_y) / len(train_x)
    grads = (train_x.T @ error + 0.01 * weights, error.sum(0))
    for i, (value, grad) in enumerate(zip((weights, bias), grads)):
        m, v = moments[2 * i], moments[2 * i + 1]
        m += 0.1 * (grad - m)
        v += 0.001 * (grad * grad - v)
        value -= 0.002 * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)

head = {'weights': weights, 'bias': bias, 'mean': mean, 'std': std}
guess = probabilities(head, X[test]).argmax(1)
accuracy = float((guess == y[test]).mean())
per_class = {name: float((guess[y[test] == i] == i).mean()) for i, name in enumerate(classes)}

out = Path('model')
out.mkdir(exist_ok=True)
np.savez_compressed(out / 'head.npz', **head)
shutil.copyfile(backbone, out / 'mobilenetv2.onnx')
(out / 'meta.json').write_text(json.dumps({
    'classes': classes, 'test_accuracy': accuracy, 'test_images': int(test.sum()),
    'train_images': int((~test).sum()), 'per_class': per_class,
}, indent=2) + '\n')
print(f'test accuracy {accuracy:.4f} on {test.sum()} images; skipped {skipped} unreadable files')
print(per_class)

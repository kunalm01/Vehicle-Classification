# Vehicle classifier

**For anyone with a photo of a vehicle: it says whether it is a car, truck, bus, motorcycle, boat or aircraft, and how sure it is.**

**[Try the live app](https://kunalm01-vehicle-classification-app-40b4zq.streamlit.app/)**

![The app: a gallery of sample photos on the left; on the right a red bin lorry identified as a truck, 98% sure](docs/app.jpg)

## How it works

```mermaid
flowchart TB
    D["<b>Data</b><br/>2,182 photos<br/>6 kinds"] --> P["<b>Prepare</b><br/>resize to<br/>224 × 224"]
    P --> A["<b>App model</b><br/>ready-made network<br/>+ one small layer"] --> R["<b>92.9% right</b><br/>434 held-back<br/>photos"]
    P --> N["<b>Notebook</b><br/>6 networks<br/>compared"] --> S["<b>98.2% right</b><br/>219 held-back<br/>photos"]
```

The two scores come from different sets of photos, so they cannot be compared directly.

## What it shows

**An answer with its doubts.** A 1906 steam lorry still reads as a truck, but with less certainty.

<img src="docs/unsure.jpg" width="380" alt="An old black and white photo of a lorry identified as a truck at 74%, with bus at 12% and motorcycle at 8%">

**How often the app is right.** Cars and aircraft are its weakest kinds.

![Table of correct answers per vehicle: aircraft 89%, boat 99%, bus 91%, car 89%, motorcycle 99%, truck 90%](docs/accuracy.png)

**The data.** Each kind has a similar number of photos.

![Bar chart of photos per class, between about 340 and 400 each](docs/data.png)

**Training the notebook's best network** (EfficientNetV2B0, not the one in the app).

![Accuracy and loss curves over 10 rounds of training; validation accuracy ends near 96%](docs/training.png)

## The design decision

The app does not run the notebook's best network. It uses MobileNetV2 exactly as published and trains only one small layer on top, so it runs without TensorFlow. [`vehicle.py`](vehicle.py) prepares photos the same way for training and for the app.

## Limits

- It always picks one of the six, even for a photo of something else.
- The app looks at a square cut from the middle of the photo, so a vehicle near the edge can be missed.
- The training photos were collected from Google Images, and near-duplicates were not removed. Both scores may be higher than you would get on your own photos.
- The notebook picked its best network by its score on the test photos, so 98.2% is likely a little optimistic.

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

<details>
<summary>Retrain, run the notebook, and all six results</summary>

**Data.** [Vehicle multi-class dataset on Kaggle](https://www.kaggle.com/datasets/kunalmadan/vehicle-multi-classification). Unzip it so that each class is a folder under `data/`.

**Retrain the app's model.** Pass a copy of the network file, not the one inside `model/`.

```bash
cp model/mobilenetv2.onnx backbone.onnx
python train.py data backbone.onnx
```

**Notebook.** [`Vehicle_Classification_.ipynb`](Vehicle_Classification_.ipynb) was written for Google Colab with a GPU: upload your `kaggle.json` to `/content/` and run all cells. Elsewhere, install `requirements-notebook.txt` and skip the cells that move `kaggle.json`, download and unzip. Training is not seeded, so scores change a little between runs.

**Notebook results** on 219 test photos (split 70% training, 20% validation, 10% test):

| Network | Accuracy | Loss |
|---|---|---|
| EfficientNetV2B0 | 98.2% | 0.066 |
| MobileNet | 95.0% | 0.110 |
| MobileNetV2 | 95.0% | 0.162 |
| InceptionV3 | 93.2% | 0.218 |
| VGG16 | 79.5% | 0.681 |
| Small network built from scratch | 42.0% | 1.475 |

</details>

Sample photos: [credits](samples/CREDITS.md).

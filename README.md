# Vehicle Multi-class Classification
![Alt Text](./gif_file.gif)

## Try it
`app.py` is a small web app: upload a photo and it names the vehicle. Run it with:

```
pip install -r requirements.txt
streamlit run app.py
```

The app uses a lighter model than the notebook's: a pretrained MobileNetV2 (from the ONNX model zoo, unchanged) with a small layer trained on this dataset by `train.py`. It was correct on **92.9%** of 434 images held back from training; trucks, aircraft and cars are its weakest classes (88 to 90%).

## Data Distribution
![Alt Text](./images/data.png)

## Data
Over 2,000 images of vehicles from 6 different classes. The classes are Boat, Bus, Car, Aircraft, Truck and Motorcycle. Images were scraped from Google Images.
The dataset has also been uploaded on kaggle.

Link : https://www.kaggle.com/datasets/kunalmadan/vehicle-multi-classification


## Performance
![Alt Text](./images/graphone.png)

## Model
The models used in this project are Local Model, EfficientNetV2B0 Model, MobileNet Model, MobileNetV2 Model, VGG16 Model and InceptionV3 Model.
Their performances are : 
| Model                  | Accuracy   | Loss     |
|------------------------|------------|----------|
| Local Model            | 0.420091   | 1.47544  |
| EfficientNetV2B0 Model | 0.981735   | 0.066271 |
| MobileNet Model        | 0.949772   | 0.110317 |
| MobileNetV2 Model      | 0.949772   | 0.161831 |
| VGG16 Model            | 0.794521   | 0.680885 |
| InceptionV3 Model      | 0.931507   | 0.218351 |

EfficientNetV2B0 showed the highest accuracy and the lowest loss.

## Accuracy
Achieved a test accuracy of **98.17%** on 219 held-out images.

## How to run
The notebook (`Vehicle_Classification_.ipynb`) was written for Google Colab with a GPU.

1. Open the notebook in Colab and upload your own `kaggle.json` API token to `/content/`.
2. Run all cells. The notebook downloads the dataset, trains the six models and evaluates them.

To run it outside Colab, install the dependencies with `pip install -r requirements-notebook.txt`, download the dataset from the Kaggle link above, unzip it so the class folders are under `data/`, and skip the cells that move `kaggle.json`, download and unzip.

The results above come from one run on a Mac CPU (about 35 minutes) with Python 3.12 and TensorFlow 2.22.

## Notes and limitations
- The split is 70% training, 20% validation and 10% test (219 images), with a fixed random seed for the split.
- The best model was chosen by its test accuracy, so 98.17% is likely a little optimistic.
- Training is not seeded, so expect the figures to move by a few points between runs, more for the small local model.

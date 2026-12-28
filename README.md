# Vehicle Multi-class Classification
![Alt Text](./gif_file.gif)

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
| Local Model            | 0.461187   | 1.42911  |
| EfficientNetV2B0 Model | 0.246575   | 1.77426  |
| MobileNet Model        | 0.917808   | 0.191116 |
| MobileNetV2 Model      | 0.954338   | 0.1597   |
| VGG16 Model            | 0.789954   | 0.652238 |
| InceptionV3 Model      | 0.899543   | 0.250821 |

MobileNetV2 Model showed the maximum accuracy and the minimum loss.

## Accuracy
Achieved a test accuracy of **95.43%**.

## How to run
The notebook (`Vehicle_Classification_.ipynb`) was written for Google Colab with a GPU.

1. Open the notebook in Colab and upload your own `kaggle.json` API token to `/content/`.
2. Run all cells. The notebook downloads the dataset, trains the six models and evaluates them.

To run it outside Colab, install the dependencies with `pip install -r requirements.txt` (Python 3.9 to 3.11), download the dataset from the Kaggle link above, unzip it so the class folders are under `data/`, and skip the cells that move `kaggle.json`, download and unzip.

## Notes and limitations
- The split is 70% training, 20% validation and 10% test (219 images), with a fixed random seed for the split.
- The best model was chosen by its test accuracy, so 95.43% is likely a little optimistic.
- The low EfficientNetV2B0 score is probably a preprocessing mismatch rather than the architecture: the Keras model rescales inputs itself and expects pixels in 0-255, while this notebook passes pixels already scaled to 0-1.

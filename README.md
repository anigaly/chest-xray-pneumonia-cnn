# Pneumonia Detection from Chest X-Rays (CNN)

A convolutional neural network built with TensorFlow / Keras that classifies chest X-ray images as **NORMAL** or **PNEUMONIA**.

![Model architecture](images/model_architecture.png)

> **Status: work in progress.** The model has been trained on the training set, but training was stopped at epoch 20 and the model has not been evaluated on the test set yet. No final accuracy is reported.

## Dataset

This project uses the [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) dataset from Kaggle. The dataset is **not included** in this repository. Download it from Kaggle and extract it locally.

| Split      | NORMAL | PNEUMONIA | Total |
|------------|-------:|----------:|------:|
| Train      | 1,341  | 3,875     | 5,216 |
| Validation | 8      | 8         | 16    |
| Test       | 234    | 390       | 624   |

![Class distribution](images/class_distribution.png)

The training set is imbalanced (about 3 pneumonia images for every normal one), and the validation set is very small.

### Sample images

![Sample chest X-rays](images/sample_xrays.png)

<sub>To create this picture, run the snippet in [Making the sample image](#making-the-sample-image) after downloading the dataset.</sub>

Expected folder layout:

```
chest_xray/
├── train/
│   ├── NORMAL/
│   └── PNEUMONIA/
├── val/
│   ├── NORMAL/
│   └── PNEUMONIA/
└── test/
    ├── NORMAL/
    └── PNEUMONIA/
```

## Model

A simple CNN built with `tf.keras.Sequential`:

| Layer                         | Output shape     |
|-------------------------------|------------------|
| Input (224 × 224 × 3)         | 224, 224, 3      |
| Conv2D 32 (3×3, ReLU) + MaxPool | 112, 112, 32   |
| Conv2D 64 (3×3, ReLU) + MaxPool | 56, 56, 64     |
| Conv2D 128 (3×3, ReLU) + MaxPool | 28, 28, 128   |
| Flatten                       | 100,352          |
| Dense 128 (ReLU) + Dropout 0.5 | 128             |
| Dense 1 (Sigmoid)             | 1                |

- Total parameters: **12,938,561**
- Optimizer: Adam
- Loss: binary cross-entropy
- Metric: accuracy
- Image size: 224 × 224, batch size 32

## Training so far

Trained on CPU (Windows, TensorFlow without GPU support). Each epoch took roughly 5 to 7 minutes.

![Training curves](images/training_curves.png)

- Training accuracy reached about **99%** after the first few epochs.
- Validation accuracy jumped between **69% and 100%**, and validation loss climbed to 2.5 by epoch 19, which points to overfitting.
- Epochs 9, 10, 14 and 15 are missing from the saved notebook output, and the run was stopped during epoch 20.
- The validation set has only 16 images, so validation numbers are not reliable.

## Getting started

### Requirements

- Python 3.12
- TensorFlow, NumPy, pandas, Matplotlib, Pillow, Jupyter

```bash
pip install tensorflow numpy pandas matplotlib pillow notebook
```

### Run

1. Clone this repository.
2. Download and extract the Kaggle dataset.
3. Open the notebook:
   ```bash
   jupyter notebook Untitled.ipynb
   ```
4. Change `data_dir` in the notebook to the path of your `chest_xray` folder.
5. Run the cells in order.

## Making the sample image

Run this in the notebook after `train_dir` is set. It saves `images/sample_xrays.png`:

```python
import random
from PIL import Image
import matplotlib.pyplot as plt

random.seed(42)
fig, axes = plt.subplots(2, 4, figsize=(12, 6))
for row, label in enumerate(["NORMAL", "PNEUMONIA"]):
    files = random.sample(list((train_dir / label).glob("*.jpeg")), 4)
    for ax, f in zip(axes[row], files):
        ax.imshow(Image.open(f), cmap="gray")
        ax.set_title(label)
        ax.axis("off")
plt.tight_layout()
plt.savefig("images/sample_xrays.png", dpi=120)
```

## Project structure

```
├── Untitled.ipynb        # notebook: data loading, model, training
├── images/               # pictures used in this README
│   ├── model_architecture.png
│   ├── class_distribution.png
│   ├── training_curves.png
│   └── sample_xrays.png  # created with the snippet above
└── README.md
```

## Roadmap

- [ ] Rescale pixel values to 0–1 (`layers.Rescaling(1./255)`)
- [ ] Handle class imbalance (class weights)
- [ ] Build a larger validation set by splitting part of the training data
- [ ] Add data augmentation and early stopping
- [ ] Evaluate on the test set (accuracy, precision, recall, confusion matrix)
- [ ] Plot training curves and save the trained model
- [ ] Try transfer learning (e.g. MobileNetV2, ResNet50)

## Disclaimer

This is an educational project. It is not a medical device and must not be used for diagnosis.

## Acknowledgements

Dataset: Kermany, D., Zhang, K., Goldbaum, M. (2018), "Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images for Classification", Mendeley Data. Hosted on Kaggle by Paul Mooney.

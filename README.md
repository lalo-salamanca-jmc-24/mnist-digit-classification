<div align="center">

# ✋ MNIST Digit Classification

![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)

**Image-to-Text Digit Recognition Pipeline**

_Transform handwritten digit images into numerical text using state-of-the-art deep learning_

[Features](#-key-features) • [Architecture](#-model-architecture) • [Getting Started](#-getting-started) • [Performance](#-model-performance)

</div>

---

## Key Features

| Feature            | Description                                   |
| ------------------ | --------------------------------------------- |
| **High Accuracy**  | Achieves ~99% accuracy on MNIST benchmark     |
| **Fast Inference** | Real-time digit prediction from images        |
| **Image Pipeline** | Complete preprocessing to prediction workflow |
| **Visualizations** | Comprehensive analysis and confusion matrix   |
| **Easy to Use**    | Simple API for digit classification           |

---

## Project Objective

> Build an end-to-end classification pipeline that takes a handwritten digit image and outputs the recognized digit (0-9) as text.

```
┌─────────────┐      ┌──────────────┐      ┌─────────────┐
│   Image     │  →   │   CNN Model  │  →   │        Text │
│   (28×28)   │      │   Inference  │      │Predicted num│
└─────────────┘      └──────────────┘      └─────────────┘
```

---

## Project Structure

```
digit classification/
│
├── digitClasification.ipynb   # Main implementation notebook
│
├── data/                      # Data directory
│   └── (MNIST dataset files)
│
└── task.txt                   # Task description
```

---

## Dataset: MNIST

The legendary **MNIST database** — the "Hello World" of computer vision:

<div align="center">

|        Metric        |      Value      |
| :------------------: | :-------------: |
| **Training Samples** |     60,000      |
|   **Test Samples**   |     10,000      |
| **Image Dimensions** | 28 × 28 pixels  |
|     **Classes**      | 10 (digits 0-9) |
|   **Color Space**    |    Grayscale    |

</div>

> **Fun Fact**: MNIST has been used in over 100,000 research papers and remains the most cited dataset in machine learning!

---

## Model Architecture

The classification pipeline uses a **Convolutional Neural Network (CNN)** optimized for digit recognition:

```
          ┌─────────────────────────────────────┐
          │        INPUT LAYER (28×28×1)        │
          └─────────────────┬───────────────────┘
                            ▼
          ┌─────────────────────────────────────┐
          │     CONV2D + ReLU + MaxPooling      │
          │      Feature Extraction Layer 1     │
          └─────────────────┬───────────────────┘
                            ▼
          ┌─────────────────────────────────────┐
          │     CONV2D + ReLU + MaxPooling      │
          │      Feature Extraction Layer 2     │
          └─────────────────┬───────────────────┘
                            ▼
          ┌─────────────────────────────────────┐
          │           FLATTEN                   │
          │        2D → 1D Transformation       │
          └─────────────────┬───────────────────┘
                            ▼
          ┌─────────────────────────────────────┐
          │       DENSE + ReLU (128)            │
          │         Fully Connected Layer       │
          └─────────────────┬───────────────────┘
                            ▼
          ┌─────────────────────────────────────┐
          │     DENSE + Softmax (10)            │
          │         Output Probabilities        │
          └─────────────────┬───────────────────┘
                            ▼
          ┌─────────────────────────────────────┐
          │        OUTPUT: Digit (0-9)          │
          └─────────────────────────────────────┘
```

---

## Pipeline Components

### 1. Data Preprocessing

```python
# Normalize pixel values to [0, 1]
X_train = X_train / 255.0
X_test = X_test / 255.0

# Reshape for CNN input (batch, height, width, channels)
X_train = X_train.reshape(-1, 28, 28, 1)
```

### 2. Model Training

```python
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(X_train, y_train, epochs=10, validation_split=0.2)
```

### 3. Prediction Pipeline

```python
def predict_digit(image):
    """
    Takes an image and returns the predicted digit.

    Args:
        image: 28x28 grayscale image (numpy array or PIL Image)

    Returns:
        str: Predicted digit as text ("0" to "9")
    """
    # Preprocess
    image = preprocess(image)

    # Predict
    prediction = model.predict(image)
    digit = np.argmax(prediction)

    return str(digit)
```

---

## Getting Started

### Prerequisites

```bash
pip install tensorflow numpy matplotlib pillow
```

### Quick Start

```python
# Load trained model
from tensorflow import keras
model = keras.models.load_model('digit_classifier.h5')

# Predict from image
from PIL import Image
import numpy as np

# Load and preprocess image
img = Image.open('test_digit.png').convert('L')
img = img.resize((28, 28))
img_array = np.array(img).reshape(1, 28, 28, 1) / 255.0

# Predict
prediction = model.predict(img_array)
digit = np.argmax(prediction)
print(f"Predicted digit: {digit}")
```

---

## Model Performance

<div align="center">

|        Metric         |           Value           |
| :-------------------: | :-----------------------: |
| **Training Accuracy** |           ~99%            |
|   **Test Accuracy**   |          98-99%           |
|   **Loss Function**   | Categorical Cross-Entropy |
|     **Optimizer**     |           Adam            |

</div>

> ⚡ **Performance Note**: The model achieves near-human accuracy on digit recognition tasks!

---

## Visualization

The notebook includes comprehensive visualizations:

- **Sample Digits** - Visual representation of training data
- **Learning Curves** - Training/validation accuracy over epochs
- **Confusion Matrix** - Class-wise prediction performance
- **Error Analysis** - Misclassified examples investigation

---

## Tech Stack

- **PyTorch** - Deep learning framework
- **NumPy** - Numerical operations
- **Matplotlib** - Visualization
- **Pillow** - Image processing
- **Jupyter Notebook** - Development environment

---

## References

- [MNIST Database](http://yann.lecun.com/exdb/mnist/)
- [PyTorch MNIST Example](https://github.com/pytorch/examples/tree/main/mnist)
- [PyTorch CNN Tutorial](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html)
- [torchvision.datasets.MNIST](https://pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html)

---

## License

This project is for educational purposes.

---

_Built as part of GDSC AIML learning track_

# 🫁 Pneumonia Detection Using Deep Learning

## Overview

This project is an end-to-end Deep Learning application that detects **Pneumonia** from **Chest X-Ray images** using a Convolutional Neural Network (CNN).

The model is trained on the Kaggle Chest X-Ray Pneumonia Dataset and deployed through a **Streamlit web application**, allowing users to upload chest X-ray images and receive real-time predictions.

---

## Project Objectives

* Detect Pneumonia from chest X-ray images.
* Build a complete Deep Learning pipeline from data exploration to deployment.
* Understand image preprocessing and TensorFlow data pipelines.
* Evaluate model performance using medical-relevant metrics.
* Deploy the trained model for real-world usage.

---

## Dataset

Dataset: Kaggle Chest X-Ray Pneumonia Dataset

### Classes

* NORMAL (0)
* PNEUMONIA (1)

### Original Dataset Distribution

| Split      | NORMAL | PNEUMONIA |
| ---------- | -----: | --------: |
| Train      |   1341 |      3875 |
| Validation |      8 |         8 |
| Test       |    234 |       390 |

### Key Observations

* Dataset is highly imbalanced.
* Pneumonia images represent approximately 74% of the dataset.
* Original validation set is extremely small.
* Test set remained untouched for final evaluation.

---

## Exploratory Data Analysis (EDA)

### Image Statistics

| Metric  | Height |   Width |
| ------- | -----: | ------: |
| Minimum |    127 |     384 |
| Maximum |   2663 |    2916 |
| Mean    | 968.07 | 1320.61 |

### Pixel Values

```text
Min Pixel = 0
Max Pixel = 255
```

### Findings

* Images are grayscale.
* Image dimensions vary significantly.
* Pneumonia images often appear cloudier than normal images.
* All images require resizing before training.

---

## Data Preprocessing

### Image Pipeline

```text
Read Image
    ↓
Decode JPEG
    ↓
Resize (224×224)
    ↓
Normalize (0–1)
    ↓
Data Augmentation
    ↓
Batching
    ↓
CNN
```

### Data Augmentation

* Random Rotation
* Random Zoom
* Random Translation

### TensorFlow Pipeline

```python
dataset.map(...)
       .shuffle(...)
       .batch(...)
       .prefetch(...)
```

---

## Model Architecture

```text
Input (224×224×1)

↓ Conv2D (32)
↓ MaxPooling

↓ Conv2D (64)
↓ MaxPooling

↓ Conv2D (64)
↓ MaxPooling

↓ Flatten

↓ Dense (128)

↓ Dropout (0.5)

↓ Dense (1, Sigmoid)
```

### Model Size

```text
Total Parameters ≈ 6.48 Million
```

---

## Training Results

| Epoch | Train Accuracy | Validation Accuracy |
| ----- | -------------: | ------------------: |
| 1     |          75.3% |               86.8% |
| 2     |          84.7% |               94.1% |
| 3     |          88.8% |               95.3% |
| 4     |          90.0% |               92.9% |
| 5     |          92.4% |               94.9% |

---

## Test Performance

### Accuracy

```text
84.8%
```

### Confusion Matrix

```text
[[153  81]
 [ 14 376]]
```

Where:

* TN = 153
* FP = 81
* FN = 14
* TP = 376

### Classification Report

#### NORMAL

```text
Precision = 0.92
Recall    = 0.65
F1 Score  = 0.76
```

#### PNEUMONIA

```text
Precision = 0.82
Recall    = 0.96
F1 Score  = 0.89
```

---

## Medical Interpretation

The most important metric in this project is:

```text
Pneumonia Recall = 96%
```

The model successfully detected:

```text
376 / 390 pneumonia cases
```

while missing only:

```text
14 / 390 cases
```

This behavior is desirable for screening applications where minimizing missed pneumonia cases is critical.

---

## Streamlit Deployment

The trained model was deployed using Streamlit.

### Features

* Upload Chest X-Ray Images
* Real-Time Predictions
* Confidence Score Display
* Simple User Interface

### Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the application:

```bash
streamlit run app.py
```

---

## Project Structure

```text
Pneumonia Detection/
│
├── app.py
├── requirements.txt
│
├── Models/
│   └── pneumonia_cnn.keras
│
├── Dataset/
│   └── chest_xray/
│
├── Notebook/
│   ├── EDA.ipynb
│   ├── Preprocessing.ipynb
│   └── Training.ipynb
│
└── README.md
```

---

## Technologies Used

* Python
* TensorFlow
* Keras
* NumPy
* Pandas
* OpenCV
* Matplotlib
* Scikit-Learn
* Streamlit

---

## Future Improvements

* GlobalAveragePooling2D
* BatchNormalization
* Class Weighting
* EarlyStopping
* ReduceLROnPlateau
* DenseNet121 Transfer Learning
* Grad-CAM Visualization
* Cloud Deployment

---

## Key Learnings

* Deep Learning workflow for Computer Vision
* TensorFlow data pipelines
* Image preprocessing and augmentation
* CNN architecture design
* Medical AI evaluation metrics
* Model deployment using Streamlit

---

## Disclaimer

This project is intended for educational and research purposes only.

It is not a medical diagnostic tool and should not be used as a substitute for professional medical advice or clinical diagnosis.

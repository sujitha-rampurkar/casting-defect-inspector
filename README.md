# 🔍 Casting Defect Inspector

### Machine Learning-Based Casting Defect Detection Using Deep Learning and Computer Vision

[![Python](https://img.shields.io/badge/Python-3.x-blue)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-red)](https://streamlit.io/)
[![MobileNetV2](https://img.shields.io/badge/Model-MobileNetV2-green)](https://keras.io/api/applications/mobilenet/)

## 🚀 Live Application

**Try the application here:**

[Open Casting Defect Inspector](https://casting-defect-inspector-bzswqkg9aybppt6ki34e6f.streamlit.app/)

## 📌 Project Overview

Casting Defect Inspector is a machine learning-based application designed to identify potential defects in casting components using image classification.

The application allows users to upload casting images and receive predictions indicating whether a component is defective or acceptable.

It uses a MobileNetV2-based deep learning model and provides an interactive interface built with Streamlit.

## 🎯 Problem Statement

Manufacturing industries need reliable ways to identify defects in casting components.

Manual inspection can take time and may lead to inconsistent results.

This project explores how deep learning and computer vision can support the inspection process by analyzing casting images and identifying potential defects.

## 🛠️ Technologies Used

- Python
- TensorFlow
- Keras
- MobileNetV2
- Streamlit
- OpenCV (if used in the implementation)
- NumPy
- Pillow
- Git and GitHub

## 🧠 Model Architecture

The project uses MobileNetV2, a convolutional neural network architecture designed for efficient image recognition.

The application processes uploaded images and passes them to the model to estimate the probability of a casting defect.

The prediction is compared against a configurable decision threshold to classify the image.

## ⚙️ Application Features

- Upload casting images.
- Analyze images using a deep learning model.
- Classify components as defective or non-defective.
- Display defect probability and confidence.
- Adjust the decision threshold.
- Display model inference time.
- Interactive web interface.

## 📸 Application Screenshots

![Casting Defect Inspector Application](app-screenshot.png.png)
![Casting Defect Inspector Application](app-screenshot.png1.png)
![Casting Defect Inspector Application](app-screenshot.png2.png)

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sujitha-rampurkar/casting-defect-inspector.git
```

### 2. Navigate to the project directory

```bash
cd casting-defect-inspector
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

Mac/Linux:

```bash
source venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

The application will open in your local browser.

## 📊 Model Performance

Model evaluation metrics will be added after testing the model against a labeled validation or test dataset.

| Evaluation Metric | Result |
|---|---|
| Accuracy | To be evaluated |
| Precision | To be evaluated |
| Recall | To be evaluated |
| F1-Score | To be evaluated |

## 🔮 Future Improvements

- Evaluate model performance using a larger labeled dataset.
- Add a confusion matrix.
- Improve defect classification performance.
- Support batch image processing.
- Add prediction history and downloadable inspection reports.
- Explore additional deep learning architectures.

## 👨‍💻 Author

**Sujitha Rampurkar**

GitHub: [sujitha-rampurkar](https://github.com/sujitha-rampurkar)

---

⭐ If you find this project interesting, feel free to explore the repository and try the live application!

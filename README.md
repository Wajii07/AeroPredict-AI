---
title: AeroPredict AI
emoji: ✈️
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# ✈️ AeroPredict AI

An intelligent web application that predicts airfoil sound pressure levels using a trained Artificial Neural Network (ANN).

## Project Overview

AeroPredict AI uses aerodynamic parameters to predict scaled sound pressure levels in decibels (dB). The project integrates machine learning with a modern, responsive Flask web application.

## Dataset

- Dataset: Airfoil Self-Noise
- Source: UCI Machine Learning Repository
- Total Records: 1,503
- Problem Type: Regression
- Target Variable: Sound Pressure

[View Original Dataset](https://archive.ics.uci.edu/dataset/291/airfoil+self-noise)

## Input Features

- Frequency (Hz)
- Angle of Attack (degrees)
- Chord Length (m)
- Free Stream Velocity (m/s)
- Suction Side Thickness (m)

## ANN Architecture

| Layer | Neurons | Activation |
|---|---|---|
| Input | 5 | None |
| Hidden Layer 1 | 64 | ReLU |
| Hidden Layer 2 | 32 | ReLU |
| Output | 1 | Linear |

## Model Configuration

- Activation Function: ReLU
- Loss Function: Huber
- Optimizer: Adam
- Epochs: 100
- Batch Size: 32
- Learning Rate: 0.001

## Lab Task 4 Test Performance

| Metric | Result |
|---|---|
| MSE | 3.959 |
| MAE | 1.3892 |
| RMSE | 1.9897 |
| R² Score | 0.921 |

## Application Features

- Modern responsive dashboard
- Real-time ANN predictions
- Input validation
- Automatic feature preprocessing
- Sample input functionality
- Model performance statistics
- Reset form functionality

## Technologies Used

- Python
- TensorFlow
- Keras
- Flask
- NumPy
- Pandas
- Scikit-learn
- HTML
- CSS
- JavaScript
- Docker
- Hugging Face Spaces

## Installation

Clone the repository and open the project directory.

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the Flask application:

```bash
python app.py
```

Open the following address in your browser:

http://127.0.0.1:5000

## How to Use

1. Open the application.
2. Enter the five aerodynamic parameters.
3. Alternatively, click Load Example.
4. Click Predict Sound Pressure.
5. View the predicted sound pressure level in decibels.

## Deployment

AeroPredict AI is deployed on Vercel using Flask and lightweight NumPy-based ANN inference.

The original ANN was trained using TensorFlow and Keras. Its trained weights, biases, and preprocessing parameters were exported into a compressed NumPy file to overcome serverless deployment size limitations.

The optimized inference engine reproduces the original neural network calculations without requiring TensorFlow on the deployment server.

## Live Application

[Launch AeroPredict AI](https://aero-predict-ai-amber.vercel.app/)

## Model Export

To export the trained TensorFlow model into the lightweight inference format:

```bash
pip install -r requirements-training.txt
python export_model.py
```

## Run Locally

```bash
pip install -r requirements.txt
python app.py
```



## Limitations

The application is an educational machine learning project. Predictions are most reliable for inputs similar to the training dataset.

## Developer

Waji Ul Hassan

Developed as part of ANN Lab Task 05.

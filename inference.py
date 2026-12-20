from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent

with np.load(BASE_DIR / 'models' / 'ann_inference.npz') as data:
    features = data['features'].tolist()

    w1 = data['w1']
    b1 = data['b1']

    w2 = data['w2']
    b2 = data['b2']

    w3 = data['w3']
    b3 = data['b3']

    imputer_values = data['imputer_values']
    scaler_mean = data['scaler_mean']
    scaler_scale = data['scaler_scale']

    target_mean = data['target_mean']
    target_scale = data['target_scale']

def predict_sound_pressure(values):
    x = np.asarray(values, dtype=np.float64)
    x = np.atleast_2d(x)

    x = np.where(np.isnan(x), imputer_values, x)

    x = ((x - scaler_mean) / scaler_scale).astype(np.float32)

    hidden1 = np.maximum(0, x @ w1 + b1)

    hidden2 = np.maximum(0, hidden1 @ w2 + b2)

    output = hidden2 @ w3 + b3

    output *= target_scale
    output += target_mean

    return output.flatten()
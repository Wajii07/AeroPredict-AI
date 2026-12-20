from pathlib import Path
import tensorflow as tf
import numpy as np
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parent

model = tf.keras.models.load_model(
    BASE_DIR / 'models' / 'ann_model.keras',
    compile=False
)

preprocessing = joblib.load(
    BASE_DIR / 'models' / 'preprocessing.joblib'
)

w1, b1, w2, b2, w3, b3 = model.get_weights()

np.savez_compressed(
    BASE_DIR / 'models' / 'ann_inference.npz',

    features=np.asarray(preprocessing['features'], dtype=str),

    w1=w1,
    b1=b1,

    w2=w2,
    b2=b2,

    w3=w3,
    b3=b3,

    imputer_values=preprocessing['imputer'].statistics_,

    scaler_mean=preprocessing['scaler'].mean_,
    scaler_scale=preprocessing['scaler'].scale_,

    target_mean=preprocessing['target_scaler'].mean_,
    target_scale=preprocessing['target_scaler'].scale_
)

print("ANN Exported Successfully")

from inference import predict_sound_pressure

samples = np.array([
    [800, 0, 0.3048, 71.3, 0.00266337],
    [1000, 0, 0.3048, 71.3, 0.00266337],
    [2000, 0, 0.3048, 71.3, 0.00266337]
])

sample_df = pd.DataFrame(
    samples,
    columns=preprocessing['features']
)

processed = preprocessing['imputer'].transform(sample_df)
processed = preprocessing['scaler'].transform(processed)

original_prediction = model.predict(processed, verbose=0)

original_prediction = preprocessing['target_scaler'].inverse_transform(
    original_prediction
).flatten()

numpy_prediction = predict_sound_pressure(samples)

print("TensorFlow Predictions:", original_prediction)
print("NumPy Predictions:", numpy_prediction)

np.testing.assert_allclose(
    original_prediction,
    numpy_prediction,
    rtol=0,
    atol=0.001
)

print("Model Verification Successful")
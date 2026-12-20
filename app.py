from flask import Flask, render_template, request
from pathlib import Path
import tensorflow as tf
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

model = tf.keras.models.load_model(
    BASE_DIR / 'models' / 'ann_model.keras',
    compile=False
)

preprocessing = joblib.load(
    BASE_DIR / 'models' / 'preprocessing.joblib'
)

imputer = preprocessing['imputer']
scaler = preprocessing['scaler']
target_scaler = preprocessing['target_scaler']
features = preprocessing['features']

fields = {
    'Frequency': {
        'label': 'Frequency',
        'unit': 'Hz',
        'sample': '800'
    },
    'Angle_of_Attack': {
        'label': 'Angle of Attack',
        'unit': '°',
        'sample': '0'
    },
    'Chord_Length': {
        'label': 'Chord Length',
        'unit': 'm',
        'sample': '0.3048'
    },
    'Free_Stream_Velocity': {
        'label': 'Free Stream Velocity',
        'unit': 'm/s',
        'sample': '71.3'
    },
    'Suction_Side_Thickness': {
        'label': 'Suction Side Thickness',
        'unit': 'm',
        'sample': '0.00266337'
    }
}

def render_page(values=None, prediction=None, error=None, status=200):
    return render_template(
        'index.html',
        features=features,
        fields=fields,
        values=values or {},
        prediction=prediction,
        error=error
    ), status

@app.route('/')
def home():
    return render_page()

@app.route('/predict', methods=['POST'])
def predict():
    values = {
        name: request.form.get(name, '').strip()
        for name in features
    }

    numbers = []

    for name in features:
        label = fields[name]['label']

        if not values[name]:
            return render_page(
                values,
                error=f'{label} is required.',
                status=400
            )

        try:
            number = float(values[name])
        except ValueError:
            return render_page(
                values,
                error=f'Enter a valid number for {label}.',
                status=400
            )

        if not np.isfinite(number):
            return render_page(
                values,
                error=f'Enter a finite number for {label}.',
                status=400
            )

        if name != 'Angle_of_Attack' and number <= 0:
            return render_page(
                values,
                error=f'{label} must be greater than zero.',
                status=400
            )

        numbers.append(number)

    try:
        input_data = pd.DataFrame(
            [numbers],
            columns=features
        )

        input_imputed = imputer.transform(input_data)
        input_scaled = scaler.transform(input_imputed)

        prediction_scaled = model.predict(
            input_scaled,
            verbose=0
        )

        prediction = target_scaler.inverse_transform(
            prediction_scaled
        )

        result = float(prediction[0][0])

        if not np.isfinite(result):
            raise ValueError('Invalid prediction')

        return render_page(
            values,
            prediction=round(result, 2)
        )

    except Exception:
        app.logger.exception('Prediction failed')

        return render_page(
            values,
            error='Prediction failed. Please check your input values.',
            status=500
        )

if __name__ == '__main__':
    app.run(debug=False)
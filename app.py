from flask import Flask, render_template, request
from inference import features, predict_sound_pressure
import numpy as np

app = Flask(__name__)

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
        result = float(predict_sound_pressure(numbers)[0])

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
from flask import Flask, render_template, request
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)

model = load_model("model/model.h5", compile=False)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    values = [float(x) for x in request.form.values()]
    features = np.array([values])

    prediction = model.predict(features)

    return render_template(
        'index.html',
        prediction_text=f"Predicted Price: {prediction[0][0]:.2f}"
    )

if __name__ == "__main__":
    app.run(debug=True)
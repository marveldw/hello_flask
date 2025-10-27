from flask import Flask, render_template, request
import pickle
import pandas as pd

# Inisialisasi Flask app
app = Flask(__name__)

# Load model dan scaler
with open('model.pkl', 'rb') as file:
    model = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

# Nama model (misalnya ada beberapa model)
model_names = ['Decision Tree', 'SVC']

# Route utama
@app.route('/')
def index():
    return render_template('index.html', model_names=model_names)

# Route untuk prediksi
@app.route('/predict', methods=['POST'])
def predict():
    selected_model = request.form['model']

    # Ambil data dari form HTML
    data = {
        'Pregnancies': int(request.form['pregnancies']),
        'Glucose': int(request.form['glucose']),
        'BloodPressure': int(request.form['blood_pressure']),
        'SkinThickness': int(request.form['skin_thickness']),
        'Insulin': int(request.form['insulin']),
        'BMI': float(request.form['bmi']),
        'DiabetesPedigreeFunction': float(request.form['diabetes_pedigree']),
        'Age': int(request.form['age'])
    }

    # Ubah ke DataFrame
    input_data = pd.DataFrame(data, index=[0])

    # Skalakan input
    input_data_scaled = scaler.transform(input_data)

    # Pilih model (misal: list of models)
    selected_model_idx = model_names.index(selected_model)
    selected_model_obj = model[selected_model_idx]

    # Prediksi
    prediction = selected_model_obj.predict(input_data_scaled)
    result = 'Diabetic' if prediction == 1 else 'Non-Diabetic'

    # Kirim hasil ke halaman
    return render_template('index.html', model_names=model_names, prediction=result)

# Jalankan server Flask
if __name__ == '__main__':
    app.run(debug=True)

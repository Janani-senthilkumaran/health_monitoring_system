# from flask import Flask, render_template, request, redirect, url_for, session

# app = Flask(__name__)
# app.secret_key = 'mysecretkey'  # Required for session usage

# @app.route('/')
# def home():
#     return render_template('index.html')

# @app.route('/predict', methods=['POST'])
# def predict():
#     name = request.form['name']
#     patient_id = request.form['patient_id']
#     age = int(request.form['age'])
#     sex = int(request.form['sex'])

#     # Dummy prediction logic
#     if age < 30:
#         prediction = "0 (Low)"
#     elif age < 60:
#         prediction = "1 (Medium)"
#     else:
#         prediction = "2 (High)"

#     # Save to session
#     session['report'] = {
#         'name': name,
#         'patient_id': patient_id,
#         'prediction': prediction
#     }

#     return redirect(url_for('report'))

# @app.route('/report')
# def report():
#     report = session.get('report')
#     if not report:
#         return redirect(url_for('home'))

#     return f"""
#         <h2>Patient Report</h2>
#         <p><b>Name:</b> {report['name']}</p>
#         <p><b>Patient ID:</b> {report['patient_id']}</p>
#         <p><b>Predicted Diabetes Risk:</b> {report['prediction']}</p>
#         <a href="/">Back to Home</a>
#     """

# if __name__ == '__main__':
#     app.run(debug=True)
from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load your trained model
model = joblib.load("rf_model.pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        name = request.form['name']
        patient_id = request.form['patient_id']
        age = int(request.form['age'])
        sex = request.form['sex']

        # Convert sex to numeric (example: Male=1, Female=0)
        sex_numeric = 1 if sex.lower() == "male" else 0

        # Prediction from model
        prediction = model.predict([[age, sex_numeric]])[0]

        # Map prediction to risk level
        if prediction == 0:
            prediction_level = "Low Risk"
        elif prediction == 1:
            prediction_level = "Medium Risk"
        else:
            prediction_level = "High Risk"

        return render_template(
            'report.html',
            name=name,
            patient_id=patient_id,
            age=age,
            sex=sex,
            prediction_level=prediction_level
        )

if __name__ == '__main__':
    app.run(debug=True)

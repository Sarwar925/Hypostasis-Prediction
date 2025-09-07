from flask import Flask, render_template, request
import pickle
import numpy as np

# Initialize app
app = Flask(__name__)

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if request.method == "POST":
        try:
            # Collect form inputs
            age = int(request.form["age"])
            bp = int(request.form["bp"])
            hr = int(request.form["hr"])
            oxy = int(request.form["oxy"])
            wbc = int(request.form["wbc"])
            glucose = int(request.form["glucose"])
            history = int(request.form["history"])

            # Features
            features = np.array([[age, bp, hr, oxy, wbc, glucose, history]])

            # Prediction
            prediction = model.predict(features)[0]
            prob = model.predict_proba(features)[0][1]

            # Result
            result = "Hypostasis Detected" if prediction == 1 else "No Hypostasis"
            confidence = round(prob * 100, 2)

            return render_template(
                "index.html",
                prediction_text=f"{result} (Confidence: {confidence}%)"
            )
        except Exception as e:
            return render_template("index.html", prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)

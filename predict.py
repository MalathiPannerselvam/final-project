import joblib
import pandas as pd

model = joblib.load("safety_model.pkl")

# Create DataFrame with feature names
location = pd.DataFrame(
    [[10.768, 78.829]],
    columns=["latitude", "longitude"]
)

prediction = model.predict(location)

if prediction[0] == 0:
    print("Area is SAFE")
else:
    print("Area is UNSAFE")
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get values from form
        latitude = float(request.form['latitude'])
        longitude = float(request.form['longitude'])
        
        # Predict using your model
        prediction = model.predict([[latitude, longitude]])
        label = 'SAFE' if prediction[0] == 0 else 'DANGER'
        
        # Send result back to template
        return render_template("index.html", result=f"Prediction: {label}")
    
    except Exception as e:
        return render_template("index.html", result=f"Error: {str(e)}")
print("Input:", input_data)
print("Prediction raw:", prediction)

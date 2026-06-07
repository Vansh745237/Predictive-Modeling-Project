import joblib
import pandas as pd

model = joblib.load("random_forest_model.pkl")

sample = pd.DataFrame({
    "Pclass":[1],
    "Sex":[1],
    "Age":[25],
    "Fare":[100]
})

prediction = model.predict(sample)

if prediction[0] == 1:
    print("Passenger Survived")
else:
    print("Passenger Did Not Survive")
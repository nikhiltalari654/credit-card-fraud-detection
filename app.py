from fastapi import FastAPI, HTTPException
import pandas as pd
import joblib

app = FastAPI(title="Credit Card Fraud Detection API")

model = joblib.load("fraud_model.pkl")

columns = joblib.load("columns.pkl")


@app.get("/")
def home():
    return {"message": "Credit Card Fraud Detection API"}


@app.get("/features")
def features():
    return {"required_features": columns}


@app.post("/predict")
def predict(data: dict):

    missing = [col for col in columns if col not in data]

    if missing:
        raise HTTPException(
            status_code=400,
            detail={"missing_columns": missing}
        )

    input_data = pd.DataFrame([data])

    input_data = input_data[columns]

    prediction = model.predict(input_data)[0]

    if prediction == 1:
        result = "Fraudulent Transaction"
    else:
        result = "Legitimate Transaction"

    return {
        "prediction": int(prediction),
        "result": result
    }

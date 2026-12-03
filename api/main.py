
import joblib
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Dry Bean Classification API")

BASE = Path(__file__).resolve().parents[1]
model = joblib.load(BASE / "models" / "best_model.pkl")
features = joblib.load(BASE / "models" / "feature_names.pkl")

class BeanInput(BaseModel):
    measurements: dict[str, float]

@app.get("/")
def home():
    return {"message": "Dry Bean Prediction API is running"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/predict")
def predict(data: BeanInput):
    missing = [f for f in features if f not in data.measurements]
    if missing:
        raise HTTPException(status_code=422, detail={"missing_features": missing})

    values = pd.DataFrame(
        [{f: data.measurements[f] for f in features}],
        columns=features
    )
    result = model.predict(values)[0]
    return {"predicted_class": str(result)}

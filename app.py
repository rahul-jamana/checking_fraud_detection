from fastapi import FastAPI
import pickle
import numpy as np

# Load trained model (use your own model.pkl here)
with open("cred_pkl", "rb") as f:
    model = pickle.load(f)

app = FastAPI()

@app.get("/")
def health():
    return {"status": "hello world"}

@app.post("/predict")
def predict(features: dict):
    # Convert dict to numpy array (ensure feature order matches training)
    X = np.array([list(features.values())])
    prob = model.predict_proba(X)[0][1]  # probability of fraud
    action = "APPROVE"
    if prob >= 0.06:
        action = "BLOCK"
    elif prob >= 0.03:
        action = "CHALLENGE"
    return {"fraud_probability": float(prob), "action": action}

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

# ✅ CORS (allow frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 🔁 Storage
history = []
latest_result = {}

# ✅ Load model & scaler
try:
    model = joblib.load("waterguard_model.pkl")
    scaler = joblib.load("scaler.pkl")
    print("✅ Model & Scaler loaded successfully")
except Exception as e:
    print("❌ Error loading model:", e)
    model = None
    scaler = None


# ✅ Input structure (with GEO)
class WaterData(BaseModel):
    ph: float
    turbidity: float
    temperature: float
    dissolved_oxygen: float
    conductivity: float
    hardness: float

    # 🌍 GEO fields
    latitude: float
    longitude: float
    location_name: str


# 🏠 Home route
@app.get("/")
def home():
    return {"message": "WaterGuard Running 🚀"}


# 📡 Latest data for frontend
@app.get("/latest")
def get_latest():
    return latest_result


# 🔮 Prediction route
@app.post("/predict")
def predict(data: WaterData):
    global history, latest_result

    if model is None or scaler is None:
        raise HTTPException(status_code=500, detail="Model not loaded")

    # 🔢 Prepare input
    input_data = np.array([[
        data.ph,
        data.turbidity,
        data.temperature,
        data.dissolved_oxygen,
        data.conductivity,
        data.hardness
    ]])

    try:
        input_scaled = scaler.transform(input_data)
        prediction = model.predict(input_scaled)[0]

        if hasattr(model, "predict_proba"):
            confidence = max(model.predict_proba(input_scaled)[0]) * 100
        else:
            confidence = 75.0

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    # 📊 Store history
    history.append(data.model_dump())
    if len(history) > 10:
        history.pop(0)

    # 🚨 Alert logic
    alert = "Normal"

    if len(history) >= 2:
        last = history[-1]
        prev = history[-2]

        if last["ph"] < prev["ph"] - 0.3:
            alert = "Warning: pH dropping"

        if last["turbidity"] > prev["turbidity"] + 2:
            alert = "Danger: Turbidity spike"

        if last["dissolved_oxygen"] < 4:
            alert = "Danger: Low oxygen"

        if (
            last["ph"] < 6 and
            last["turbidity"] > 5 and
            last["dissolved_oxygen"] < 4
        ):
            alert = "CRITICAL: Water contaminated"

    # 🧠 Model status
    if prediction == 0:
        status = "Safe"
    elif prediction == 1:
        status = "Warning"
    else:
        status = "Danger"

    # 🔀 Hybrid decision
    final_status = status

    if "CRITICAL" in alert:
        final_status = "Danger"
    elif "Danger" in alert and confidence < 80:
        final_status = "Danger"
    elif "Warning" in alert and confidence < 70:
        final_status = "Warning"

    # 📉 Risk score
    risk_score = 0

    if status == "Safe":
        risk_score += 20
    elif status == "Warning":
        risk_score += 50
    else:
        risk_score += 80

    risk_score += (100 - confidence) * 0.3

    if "CRITICAL" in alert:
        risk_score += 30
    elif "Danger" in alert:
        risk_score += 20
    elif "Warning" in alert:
        risk_score += 10

    risk_score = min(100, round(risk_score, 2))

    if risk_score < 30:
        risk_level = "Low"
    elif risk_score < 70:
        risk_level = "Medium"
    else:
        risk_level = "High"

    # 📦 Final response (with GEO)
    latest_result = {
        "status": final_status,
        "model_status": status,
        "confidence": round(confidence, 2),
        "trend_alert": alert,
        "risk_score": risk_score,
        "risk_level": risk_level,
        "history_count": len(history),

        # 🌍 GEO
        "latitude": data.latitude,
        "longitude": data.longitude,
        "location": data.location_name
    }

    return latest_result


# 🚀 Run server
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
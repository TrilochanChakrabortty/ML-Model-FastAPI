from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import pickle
import pandas as pd

app = FastAPI(title="Student Dropout Prediction System")

# Load artifacts
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
features = pickle.load(open("features.pkl", "rb"))

# Templates & static
templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

class StudentInput(BaseModel):
    age: int
    attendance_rate: int
    study_hours_per_week: int
    failures: int
    parental_education_years: int
    internet_access: int
    scholarship: int
    gender_M: int
    family_income_level_Low: int
    family_income_level_Medium: int

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
def predict_dropout(data: StudentInput):
    df = pd.DataFrame([data.dict()])
    df = df.reindex(columns=features, fill_value=0)
    df_scaled = scaler.transform(df)

    pred = model.predict(df_scaled)[0]
    prob = model.predict_proba(df_scaled)[0][1]

    return {
        "prediction": "Dropout Risk" if pred == 1 else "No Dropout Risk",
        "probability": round(prob * 100, 2)
    }

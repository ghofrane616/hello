# api/main.py

from pathlib import Path
import joblib  # pyright: ignore[reportMissingImports]
import json

from fastapi import FastAPI, HTTPException  # pyright: ignore[reportMissingImports]
from pydantic import BaseModel  # pyright: ignore[reportMissingImports]
from fastapi.responses import FileResponse  # pyright: ignore[reportMissingImports]
from fastapi.staticfiles import StaticFiles  # pyright: ignore[reportMissingImports]
from fastapi.middleware.cors import CORSMiddleware  # pyright: ignore[reportMissingImports]

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

# ML models
CANCER_MODEL_PATH = MODELS_DIR / "cancer_knn_model.joblib"
CANCER_META_PATH = MODELS_DIR / "cancer_metadata.json"
DIABETES_MODEL_PATH = MODELS_DIR / "diabetes_knn_model.joblib"
DIABETES_META_PATH = MODELS_DIR / "diabetes_metadata.json"

if not CANCER_MODEL_PATH.exists() or not CANCER_META_PATH.exists():
    raise RuntimeError("Lancez d'abord : python ml/train_cancer_models.py")

cancer_model = joblib.load(CANCER_MODEL_PATH)
with open(CANCER_META_PATH, "r", encoding="utf-8") as f:
    cancer_metadata = json.load(f)
CANCER_CLASS_LABELS = cancer_metadata["class_labels"]
CANCER_FEATURE_API_NAMES = cancer_metadata["feature_api_names"]

if not DIABETES_MODEL_PATH.exists() or not DIABETES_META_PATH.exists():
    raise RuntimeError("Lancez d'abord : python ml/train_diabetes_models.py")

diabetes_model = joblib.load(DIABETES_MODEL_PATH)
with open(DIABETES_META_PATH, "r", encoding="utf-8") as f:
    diabetes_metadata = json.load(f)
DIABETES_CLASS_LABELS = diabetes_metadata["class_labels"]
DIABETES_FEATURE_API_NAMES = diabetes_metadata["feature_api_names"]

app = FastAPI(
    title="Système médical ML + DL",
    version="1.0.0",
    description="Prédiction du cancer du sein et du diabète (ML, avec scripts DL séparés)",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/frontend", StaticFiles(directory=str(BASE_DIR / "frontend")), name="frontend")


@app.get("/", include_in_schema=False)
def serve_frontend():
    return FileResponse(str(BASE_DIR / "frontend" / "index.html"))


class CancerInput(BaseModel):
    mean_radius: float
    mean_texture: float
    mean_perimeter: float
    mean_area: float
    mean_smoothness: float


class CancerPrediction(BaseModel):
    predicted_class_index: int
    predicted_class_label: str
    probability_malignant: float
    probability_benign: float


@app.post("/predict/cancer", response_model=CancerPrediction)
def predict_cancer(data: CancerInput):
    try:
        values = [getattr(data, f) for f in CANCER_FEATURE_API_NAMES]
    except AttributeError as e:
        raise HTTPException(status_code=400, detail=str(e))

    X = [values]
    y_proba = cancer_model.predict_proba(X)[0]
    y_pred = cancer_model.predict(X)[0]

    return CancerPrediction(
        predicted_class_index=int(y_pred),
        predicted_class_label=CANCER_CLASS_LABELS[int(y_pred)],
        probability_malignant=float(y_proba[0]),
        probability_benign=float(y_proba[1]),
    )


class DiabetesInput(BaseModel):
    pregnancies: float
    glucose: float
    blood_pressure: float
    skin_thickness: float
    insulin: float
    bmi: float
    diabetes_pedigree_function: float
    age: float


class DiabetesPrediction(BaseModel):
    predicted_class_index: int
    predicted_class_label: str
    probability_non_diabetic: float
    probability_diabetic: float


@app.post("/predict/diabetes", response_model=DiabetesPrediction)
def predict_diabetes(data: DiabetesInput):
    try:
        values = [getattr(data, f) for f in DIABETES_FEATURE_API_NAMES]
    except AttributeError as e:
        raise HTTPException(status_code=400, detail=str(e))

    X = [values]
    y_proba = diabetes_model.predict_proba(X)[0]
    y_pred = diabetes_model.predict(X)[0]

    return DiabetesPrediction(
        predicted_class_index=int(y_pred),
        predicted_class_label=DIABETES_CLASS_LABELS[int(y_pred)],
        probability_non_diabetic=float(y_proba[0]),
        probability_diabetic=float(y_proba[1]),
    )

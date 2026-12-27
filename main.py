from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

import joblib
from pathlib import Path

app = FastAPI(title="Iris Flower Classification")

BASE_DIR = Path(__file__).resolve().parent

# Load trained model
model = joblib.load(BASE_DIR / "iris_pipeline.pkl")

# Flower names
flower_names = ["Setosa", "Versicolor", "Virginica"]

# Configure HTML templates
templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)

# Configure static files
app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static"
)


# Home page
@app.get("/", response_class=HTMLResponse)
def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"prediction": None}
    )


# Prediction endpoint
@app.post("/predict", response_class=HTMLResponse)
def predict(
    request: Request,
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...)
):

    # Prepare input
    features = [[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]]

    # Predict using trained model
    prediction = model.predict(features)[0]

    # Convert prediction into flower name
    flower = flower_names[int(prediction)]

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"prediction": flower}
    )
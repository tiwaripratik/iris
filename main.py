from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import joblib
from pathlib import Path



app = FastAPI(title="Iris Flower Classification")

BASE_DIR = Path(__file__).resolve().parent




model = joblib.load(BASE_DIR / "iris_pipeline.pkl")

flower_names = ["Setosa", "Versicolor", "Virginica"]




templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)

app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static"
)



class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float




@app.get("/", response_class=HTMLResponse)
def home(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"prediction": None}
    )




@app.post("/predict")
def predict(data: IrisInput):

    features = [[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]]

    prediction = model.predict(features)[0]

    flower = flower_names[int(prediction)]

    return {
        "prediction": int(prediction),
        "flower_name": flower
    }




@app.post("/form-predict", response_class=HTMLResponse)
def form_predict(
    request: Request,
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...)
):

    features = [[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]]

    prediction = model.predict(features)[0]

    flower = flower_names[int(prediction)]

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"prediction": flower}
    )
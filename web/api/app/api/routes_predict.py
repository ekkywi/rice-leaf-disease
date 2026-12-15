from fastapi import APIRouter, File, HTTPException, UploadFile
from PIL import Image

from app.schemas.predict import PredictResponse
from app.services.predictor import get_predictor

router = APIRouter(tags=["predict"])


@router.post("/predict", response_model=PredictResponse, response_model_by_alias=True)
async def predict(file: UploadFile = File(...)) -> dict:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    p = get_predictor()
    if not p.ready:
        raise HTTPException(status_code=500, detail=p.error or "Model not ready")
    
    try:
        image = Image.open(file.file)
        return p.predict(image)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
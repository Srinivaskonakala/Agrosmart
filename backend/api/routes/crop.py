from fastapi import APIRouter, HTTPException
from backend.models.schemas import CropPredictionRequest, CropPredictionResponse
from backend.services.ml_service import ml_service

router = APIRouter()

@router.post("/predict", response_model=CropPredictionResponse)
async def predict_crop(request: CropPredictionRequest):
    """
    Accepts temperature and soil_type as JSON and returns
    the recommended crop based on the trained ML model.
    """
    try:
        recommended = ml_service.predict_crop(request.temperature, request.soil_type)
        return CropPredictionResponse(
            temperature=request.temperature,
            soil_type=request.soil_type,
            recommended_crop=recommended
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")

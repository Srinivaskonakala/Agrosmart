from fastapi import APIRouter, UploadFile, File, HTTPException
from backend.models.schemas import DiseasePredictionResponse
from backend.services.ml_service import ml_service

router = APIRouter()

@router.post("/predict", response_model=DiseasePredictionResponse)
async def predict_disease(file: UploadFile = File(...)):
    """
    Accepts an image upload (JPEG/PNG) of a plant leaf and returns
    the predicted disease, confidence score, and treatment recommendation.
    """
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(
            status_code=400, 
            detail="Invalid file type. Please upload a JPEG or PNG image."
        )

    try:
        # Read file automatically without saving to disk
        contents = await file.read()
        
        # Pass bytes to the ML Service
        result = ml_service.predict_disease(contents)
        
        return DiseasePredictionResponse(**result)
        
    except FileNotFoundError as e:
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Image processing error: {str(e)}")

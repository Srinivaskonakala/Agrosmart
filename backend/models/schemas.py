from pydantic import BaseModel, Field

class CropPredictionRequest(BaseModel):
    temperature: float = Field(..., description="Temperature in Celsius", example=25.5)
    soil_type: str = Field(..., description="Type of soil (e.g., loamy, sandy, clay)", example="loamy")

class CropPredictionResponse(BaseModel):
    temperature: float
    soil_type: str
    recommended_crop: str
    
class DiseasePredictionResponse(BaseModel):
    disease_name: str
    confidence_score: float
    treatment_recommendation: str

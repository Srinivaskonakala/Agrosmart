from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn
import joblib
import os
import io
import numpy as np
import tensorflow as tf
from PIL import Image

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.services.treatment_service import get_treatment_recommendation

app = FastAPI(
    title="AgroSmart AI Backend",
    description="FastAPI backend for Crop Recommendation and Plant Disease Detection"
)

# Allow CORS so the Flask frontend on port 5000 can talk to FastAPI on port 8000
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins (e.g. http://127.0.0.1:5000)
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (POST, GET, etc.)
    allow_headers=["*"],  # Allows all headers
)

# ---------------------------------------------------------
# Define Input/Output Schemas
# ---------------------------------------------------------
class CropRequest(BaseModel):
    temperature: float = Field(..., description="Temperature in Celsius")
    soil_type: str = Field(..., description="Type of soil (e.g., loamy, sandy, clay)")

class CropResponse(BaseModel):
    recommended_crop: str

class DiseaseResponse(BaseModel):
    disease_name: str
    recommended_pesticide: str
    prevention_tips: str

# ---------------------------------------------------------
# Global ML Model Variables
# ---------------------------------------------------------
# We load these once when the application starts
crop_model = None
crop_encoder = None
disease_model = None
class_indices = {}

def load_models():
    """Load the trained machine learning models into memory."""
    global crop_model, crop_encoder, disease_model, class_indices
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # Load tabular model for crops
    try:
        crop_model = joblib.load(os.path.join(base_dir, 'ml_models', 'crop_recommendation', 'crop_model.pkl'))
        crop_encoder = joblib.load(os.path.join(base_dir, 'ml_models', 'crop_recommendation', 'label_encoder.pkl'))
    except FileNotFoundError:
        print("Warning: Crop models not found. Please train them first.")

    # Load CNN for diseases
    try:
        disease_model_path = os.path.join(base_dir, 'ml_models', 'disease_detection', 'disease_model.h5')
        if os.path.exists(disease_model_path):
            disease_model = tf.keras.models.load_model(disease_model_path)
        
        # We'll use a hardcoded dict here for simplicity, but normally you'd load from class_indices.json
        class_indices = {0: "Apple_Black_rot", 1: "Apple_Healthy", 2: "Potato_Late_Blight", 3: "Powdery_Mildew", 4: "Tomato_Early_Blight"}
    except Exception as e:
        print(f"Warning: Disease models could not be loaded. {e}")

# Call model loader on startup
@app.on_event("startup")
async def startup_event():
    load_models()

# ---------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------

@app.post("/recommend-crop", response_model=CropResponse)
async def recommend_crop(request: CropRequest):
    """
    Predicts the best crop given temperature and soil type.
    """
    if crop_model is None or crop_encoder is None:
        raise HTTPException(status_code=500, detail="Crop model is not loaded on the server.")
        
    try:
        # Encode the string soil type to a number
        soil_encoded = crop_encoder.transform([request.soil_type.lower()])[0]
        
        # Predict using Decision Tree
        prediction = crop_model.predict([[request.temperature, soil_encoded]])
        
        return CropResponse(recommended_crop=prediction[0].upper())
        
    except ValueError:
        raise HTTPException(status_code=400, detail=f"Invalid soil type: {request.soil_type}")

@app.post("/detect-disease", response_model=DiseaseResponse)
async def detect_disease(file: UploadFile = File(...)):
    """
    Predicts the plant disease from an uploaded leaf image and returning treatment specifics.
    """
    if disease_model is None:
        raise HTTPException(status_code=500, detail="Disease CNN logic is not loaded on the server.")
        
    if file.content_type not in ["image/jpeg", "image/png", "image/jpg"]:
        raise HTTPException(status_code=400, detail="File must be a JPEG or PNG image.")

    try:
        # 1. Read the uploaded file bytes
        # Using synchronous read to avoid [Errno 22] SpooledTemporaryFile issue on Windows
        contents = file.file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
        
        # 2. Preprocess the image to match MobileNetV2 inputs (224x224, normalized)
        image = image.resize((224, 224))
        img_array = tf.keras.preprocessing.image.img_to_array(image)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        
        # 3. Model Prediction
        predictions = disease_model.predict(img_array)
        class_idx = np.argmax(predictions[0])
        disease_name_predicted = class_indices.get(class_idx, "Unknown Disease").replace("_", " ")

        # 4. Expert System Lookup (from treatment_service.py)
        treatment_data = get_treatment_recommendation(disease_name_predicted)

        return DiseaseResponse(
            disease_name=disease_name_predicted,
            recommended_pesticide=treatment_data["pesticide"],
            prevention_tips=treatment_data["prevention"]
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to process image: {str(e)}")

# Instruction block when run directly
if __name__ == "__main__":
    print("="*60)
    print("Starting AgroSmart FastAPI Backend Server")
    print("To run this server via CLI, use:")
    print("  uvicorn backend.main_api:app --reload")
    print("API Documentation is located at: http://localhost:8000/docs")
    print("="*60)
    
    uvicorn.run("backend.main_api:app", host="0.0.0.0", port=8000, reload=True)

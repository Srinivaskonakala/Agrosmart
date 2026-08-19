from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.api.routes import crop, disease

app = FastAPI(
    title="AgroSmart AI API",
    description="API for Crop Recommendation and Plant Disease Detection",
    version="1.0.0"
)

# Configure CORS so the frontend HTML/JS can communicate with this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with your actual frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API Routers
app.include_router(crop.router, prefix="/api/crop", tags=["Crop Recommendation"])
app.include_router(disease.router, prefix="/api/disease", tags=["Disease Detection"])

@app.get("/")
def root():
    return {"message": "Welcome to the AgroSmart AI API", "status": "online"}

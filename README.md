# AgroSmart AI System

This project contains an AI-powered agriculture recommendation and disease detection system.

## Project Structure

```
AgroSmart/
│
├── backend/                   # FastAPI backend application
│   ├── main.py                # Entry point for the FastAPI server
│   ├── api/
│   │   └── routes/            # API endpoints
│   │       ├── crop.py        # /api/crop - handles crop recommendation requests
│   │       └── disease.py     # /api/disease - handles image upload & disease prediction
│   ├── core/
│   │   └── config.py          # Application configuration settings
│   ├── models/
│   │   └── schemas.py         # Pydantic models for request/response validation
│   └── services/
│       └── ml_service.py      # Business logic to load/run ML & CNN models
│
├── ml_models/                 # Machine Learning training scripts & saved models
│   ├── crop_recommendation/
│   │   └── train.py           # Script to train and save the Random Forest model
│   └── disease_detection/
│       └── train_cnn.py       # Script to train the Convolutional Neural Network (CNN)
│
├── datasets/                  # Directory to place training data (CSV and image folders)
│
└── requirements.txt           # Python dependencies (FastAPI, TensorFlow, Scikit-Learn)
```

## How to Run the Project

### 1. Setup Environment
First, create a virtual environment and install the dependencies:
```bash
python -m venv venv
venv\Scripts\activate   # On Windows
# source venv/bin/activate  # On macOS/Linux

pip install -r requirements.txt
```

### 2. Prepare the Models
Before running the API, you must train your models (or place pre-trained `.pkl`/`.h5` files in the `ml_models` directory).

**Train Crop Model (Random Forest):**
```bash
python ml_models/crop_recommendation/train.py
```

**Train Disease Model (CNN):**
```bash
python ml_models/disease_detection/train_cnn.py
```

### 3. Start the FastAPI Server
Run the backend server using Uvicorn:
```bash
uvicorn backend.main:app --reload
```
The API will be available at `http://localhost:8000`.

### 4. API Documentation
FastAPI automatically generates interactive API documentation. Once the server is running, visit:
- **Swagger UI:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

## API Endpoints Overview
* `POST /api/crop/predict` - Accepts JSON payload (N, P, K, Temp, Humidity, pH, Rainfall) and returns the recommended crop.
* `POST /api/disease/predict` - Accepts a `multipart/form-data` image upload of a leaf and returns the predicted disease and confidence score.

import os
import joblib
import json
import numpy as np
import tensorflow as tf
from PIL import Image
from backend.services.treatment_service import get_treatment_recommendation

class MLService:
    def __init__(self):
        self.base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        
        # Paths for Crop Recommendation Model
        self.crop_model_path = os.path.join(self.base_dir, 'ml_models', 'crop_recommendation', 'crop_model.pkl')
        self.crop_encoder_path = os.path.join(self.base_dir, 'ml_models', 'crop_recommendation', 'label_encoder.pkl')
        
        # Paths for Disease Detection Model
        self.disease_model_path = os.path.join(self.base_dir, 'ml_models', 'disease_detection', 'disease_model.h5')
        self.class_indices_path = os.path.join(self.base_dir, 'ml_models', 'disease_detection', 'class_indices.json')

        # Lazy Loading variables
        self._crop_model = None
        self._crop_encoder = None
        self._disease_model = None
        self._class_indices = None

    def _load_crop_model(self):
        if self._crop_model is None or self._crop_encoder is None:
            if not os.path.exists(self.crop_model_path) or not os.path.exists(self.crop_encoder_path):
                raise FileNotFoundError("Crop model or encoder not found. Please train it first.")
            self._crop_model = joblib.load(self.crop_model_path)
            self._crop_encoder = joblib.load(self.crop_encoder_path)

    def _load_disease_model(self):
        if self._disease_model is None or self._class_indices is None:
            if not os.path.exists(self.disease_model_path):
                 raise FileNotFoundError("Disease model not found. Please train it first.")
            
            # Load the Top Model (which MobileNet was trained against)
            self._disease_model = tf.keras.models.load_model(self.disease_model_path)
            
            if os.path.exists(self.class_indices_path):
                with open(self.class_indices_path, 'r') as f:
                    self._class_indices = json.load(f)
            else:
                 # Default fallback if dictionary wasn't saved
                 self._class_indices = {"Apple_Black_rot": 0, "Apple_Healthy": 1}

    def predict_crop(self, temperature: float, soil_type: str) -> str:
        self._load_crop_model()
        
        try:
            # The encoder expects an array-like object
            soil_encoded = self._crop_encoder.transform([soil_type.lower()])[0]
        except ValueError:
            raise ValueError(f"Unknown soil type: '{soil_type}'. Known types are usually {list(self._crop_encoder.classes_)}")
            
        input_features = [[temperature, soil_encoded]]
        prediction = self._crop_model.predict(input_features)
        return prediction[0].upper()

    def predict_disease(self, image_bytes: bytes) -> dict:
        self._load_disease_model()
        
        # 1. Load and process Image using PIL
        import io
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB (in case of PNG with transparency)
        if image.mode != "RGB":
             image = image.convert("RGB")
             
        # Resize to expected 224x224 input size
        image = image.resize((224, 224))
        img_array = tf.keras.preprocessing.image.img_to_array(image)
        
        # Batch dimension and normalization (Rescaling 1./255 as trained)
        img_array = np.expand_dims(img_array, axis=0) / 255.0
        
        # 2. Predict
        predictions = self._disease_model.predict(img_array)
        class_idx = np.argmax(predictions[0])
        confidence = float(np.max(predictions[0]))
        
        # 3. Decode Class Name
        # Invert the dict { "Apple_Healthy": 0 } -> { 0: "Apple_Healthy" }
        inv_map = {v: k for k, v in self._class_indices.items()}
        disease_name = inv_map.get(class_idx, "Unknown Disease")
        
        # Make it human readable by replacing underscores
        disease_name = disease_name.replace("_", " ")

        # 4. Get treatment recommendations from the expert system
        treatment_data = get_treatment_recommendation(disease_name)
        
        # Format the treatment text for the frontend
        treatment = f"{treatment_data['pesticide']} Prevention: {treatment_data['prevention']}"

        return {
            "disease_name": disease_name,
            "confidence_score": confidence * 100.0,
            "treatment_recommendation": treatment
        }

# Singleton instance
ml_service = MLService()

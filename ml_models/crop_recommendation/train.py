import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

def create_sample_dataset():
    """
    Creates a small sample dataset containing temperature and soil_type
    as inputs, and the recommended_crop as the output.
    """
    data = {
        'temperature': [25.5, 30.2, 22.1, 28.5, 35.0, 18.2, 24.5, 29.8, 32.1, 20.0],
        'soil_type': ['loamy', 'sandy', 'clay', 'loamy', 'sandy', 'clay', 'loamy', 'sandy', 'sandy', 'clay'],
        'recommended_crop': ['wheat', 'maize', 'rice', 'wheat', 'maize', 'rice', 'wheat', 'maize', 'maize', 'rice']
    }
    df = pd.DataFrame(data)
    print("Sample Dataset Created:")
    print(df.head(), "\n")
    return df

def train_crop_model():
    """
    Trains a Decision Tree Classifier to recommend crops based on
    temperature and soil_type.
    """
    df = create_sample_dataset()

    # Encode categorical variable 'soil_type'
    # 'loamy': 1, 'sandy': 2, 'clay': 0
    label_encoder = LabelEncoder()
    df['soil_type_encoded'] = label_encoder.fit_transform(df['soil_type'])
    
    # Save the label encoder to convert user string inputs during prediction later
    encoder_path = os.path.join(os.path.dirname(__file__), 'label_encoder.pkl')
    joblib.dump(label_encoder, encoder_path)

    # Features (X) and Target (y)
    X = df[['temperature', 'soil_type_encoded']]
    y = df['recommended_crop']

    # Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Initialize and Train the Decision Tree Classifier
    model = DecisionTreeClassifier(random_state=42)
    model.fit(X_train, y_train)

    # Evaluate the model
    accuracy = model.score(X_test, y_test)
    print(f"Model Accuracy on Test Data: {accuracy * 100:.2f}%\n")

    # Save the trained model using joblib
    model_path = os.path.join(os.path.dirname(__file__), 'crop_model.pkl')
    joblib.dump(model, model_path)
    print(f"Model saved successfully to '{model_path}'")

def predict_crop(temperature, soil_type_str):
    """
    Loads the trained model and label encoder, and predicts the crop.
    """
    model_path = os.path.join(os.path.dirname(__file__), 'crop_model.pkl')
    encoder_path = os.path.join(os.path.dirname(__file__), 'label_encoder.pkl')

    try:
        model = joblib.load(model_path)
        encoder = joblib.load(encoder_path)
    except FileNotFoundError:
        print("Model or Encoder not found! Please run train_crop_model() first.")
        return

    # Encode the input soil type using the saved encoder
    try:
        soil_encoded = encoder.transform([soil_type_str])[0]
    except ValueError:
        print(f"Unknown soil type: '{soil_type_str}'. Try 'loamy', 'sandy', or 'clay'.")
        return

    # Predict
    input_data = [[temperature, soil_encoded]]
    prediction = model.predict(input_data)
    
    return prediction[0]

if __name__ == "__main__":
    # 1. Train the model and save it
    train_crop_model()

    # 2. Test the prediction function
    test_temp = 27.0
    test_soil = 'loamy'
    
    print(f"Testing Prediction...")
    print(f"Input -> Temperature: {test_temp}°C, Soil: '{test_soil}'")
    
    recommended = predict_crop(test_temp, test_soil)
    if recommended:
        print(f"Result -> Recommended Crop: {recommended.upper()}")

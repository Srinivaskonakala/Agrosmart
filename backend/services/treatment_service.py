# backend/services/treatment_service.py

def get_treatment_recommendation(disease_name: str) -> dict:
    """
    Acts as an agricultural expert database.
    Accepts a detected plant disease name and returns the recommended
    pesticide and prevention tips.
    """
    
    # Normalize the string to make lookups easier (e.g. "Tomato_Early_Blight" -> "tomato early blight")
    disease_key = disease_name.lower().replace("_", " ").strip()
    
    treatments_db = {
        "tomato early blight": {
            "pesticide": "Chlorothalonil or Copper-based fungicides.",
            "prevention": "Ensure good air circulation, avoid overhead watering, and remove infected bottom leaves."
        },
        "potato late blight": {
            "pesticide": "Mancozeb or Chlorothalonil applied every 7-10 days.",
            "prevention": "Plant certified disease-free seed potatoes, destroy volunteer potatoes, and avoid watering late in the day."
        },
        "powdery mildew": {
            "pesticide": "Sulfur-based fungicides or Neem oil.",
            "prevention": "Plant resistant varieties, prune to improve airflow, and avoid excessive nitrogen fertilizer."
        },
        "apple black rot": {
            "pesticide": "Captan or Myclobutanil fungicides applied shortly after petal fall.",
            "prevention": "Prune out dead wood, remove mummified fruit, and clear fallen debris from the orchard floor."
        },
        "apple healthy": {
            "pesticide": "None required.",
            "prevention": "Continue standard seasonal care and nutrient management."
        },
        "tomato healthy": {
            "pesticide": "None required.",
            "prevention": "Maintain consistent soil moisture and stake plants to keep leaves off the soil."
        }
    }

    # Default fallback if the disease isn't uniquely mapped yet
    fallback_treatment = {
        "pesticide": "Consult a local agricultural extension office for area-specific chemical controls.",
        "prevention": "Isolate the infected plant, ensure proper drainage, and avoid wetting foliage during irrigation."
    }

    return treatments_db.get(disease_key, fallback_treatment)

if __name__ == "__main__":
    # Test the agricultural expert function
    
    test_diseases = ["Tomato Early Blight", "Powdery Mildew", "Unknown Alien Fungus"]
    
    print("--- AgroSmart Treatment System Test ---\n")
    for d in test_diseases:
        print(f"Detected Disease: {d}")
        treatment = get_treatment_recommendation(d)
        print(f" > Recommended Pesticide: {treatment['pesticide']}")
        print(f" > Prevention Tips:     {treatment['prevention']}\n")

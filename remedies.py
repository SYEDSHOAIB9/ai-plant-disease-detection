REMEDY_DB = {
    "Tomato___Early_blight": {
        "crop": "Tomato",
        "disease": "Early Blight (Alternaria solani)",
        "severity": "Moderate",
        "preventive": [
            "Practice crop rotation (avoid planting tomatoes/potatoes in the same soil for 2-3 years).",
            "Water at the base of the plant to keep foliage dry.",
            "Mulch around the base to prevent soil spores from splashing onto lower leaves."
        ],
        "curative": [
            "Remove and destroy infected lower leaves immediately.",
            "Apply copper-based fungicide or Mancozeb / Chlorothalonil as per label dosage.",
            "Improve air circulation by pruning dense foliage."
        ]
    },
    "Tomato___Late_blight": {
        "crop": "Tomato",
        "disease": "Late Blight (Phytophthora infestans)",
        "severity": "High",
        "preventive": [
            "Use certified disease-free seeds and resistant tomato varieties.",
            "Avoid overhead irrigation, especially in cool and humid weather.",
            "Maintain adequate plant spacing for fast leaf drying."
        ],
        "curative": [
            "Remove severely infected plants immediately to stop rapid spread.",
            "Spray systemic fungicides such as Metalaxyl + Mancozeb or Azoxystrobin.",
            "Monitor neighboring plants daily for water-soaked dark lesions."
        ]
    },
    "Tomato___Bacterial_spot": {
        "crop": "Tomato",
        "disease": "Bacterial Spot (Xanthomonas spp.)",
        "severity": "Moderate",
        "preventive": [
            "Use pathogen-free seeds or hot-water treated seeds.",
            "Avoid working in the field when foliage is wet.",
            "Sanitize pruning tools regularly."
        ],
        "curative": [
            "Apply copper hydroxide + Mancozeb sprays at 7-10 day intervals.",
            "Remove heavily spotted leaves and keep weeds under control."
        ]
    },
    "Tomato___healthy": {
        "crop": "Tomato",
        "disease": "Healthy Leaf",
        "severity": "None",
        "preventive": [
            "Continue balanced NPK fertilization and regular watering.",
            "Inspect undersides of leaves weekly for early signs of pests or spots."
        ],
        "curative": [
            "No treatment required. Your plant appears healthy."
        ]
    },
    "Potato___Early_blight": {
        "crop": "Potato",
        "disease": "Early Blight (Alternaria solani)",
        "severity": "Moderate",
        "preventive": [
            "Use certified seed tubers and rotate crops every 2-3 seasons.",
            "Maintain adequate nitrogen and potassium levels to strengthen plant vigor."
        ],
        "curative": [
            "Apply Mancozeb or Chlorothalonil fungicide when early concentric spots appear.",
            "Remove crop debris after harvest."
        ]
    },
    "Potato___Late_blight": {
        "crop": "Potato",
        "disease": "Late Blight (Phytophthora infestans)",
        "severity": "High",
        "preventive": [
            "Hill soil well around stems to protect tubers from spores.",
            "Eliminate volunteer potato plants and cull piles."
        ],
        "curative": [
            "Apply protective fungicides (Cymoxanil + Mancozeb or Metalaxyl) promptly.",
            "Destroy infected haulms before harvest to prevent tuber rot."
        ]
    },
    "Potato___healthy": {
        "crop": "Potato",
        "disease": "Healthy Leaf",
        "severity": "None",
        "preventive": [
            "Maintain proper drainage and regular field monitoring."
        ],
        "curative": [
            "No treatment required."
        ]
    },
    "Pepper,_bell___Bacterial_spot": {
        "crop": "Bell Pepper",
        "disease": "Bacterial Spot",
        "severity": "Moderate",
        "preventive": [
            "Plant resistant varieties and avoid overhead watering.",
            "Rotate away from peppers and tomatoes for at least 2 years."
        ],
        "curative": [
            "Apply fixed copper bactericide mixed with Mancozeb.",
            "Remove infected leaves and avoid handling wet plants."
        ]
    },
    "Pepper,_bell___healthy": {
        "crop": "Bell Pepper",
        "disease": "Healthy Leaf",
        "severity": "None",
        "preventive": [
            "Maintain consistent soil moisture and balanced nutrients."
        ],
        "curative": [
            "No treatment required."
        ]
    }
}


def get_remedy(class_name: str) -> dict:
    if class_name in REMEDY_DB:
        return REMEDY_DB[class_name]

    parts = class_name.split("___")
    crop = parts[0].replace("_", " ").replace(",", "")
    disease = parts[1].replace("_", " ") if len(parts) > 1 else class_name

    if "healthy" in disease.lower():
        return {
            "crop": crop,
            "disease": "Healthy Leaf",
            "severity": "None",
            "preventive": [
                "Continue regular watering, proper sunlight, and balanced fertilization.",
                "Inspect leaves periodically for early symptoms."
            ],
            "curative": ["No treatment required. The leaf is healthy."]
        }

    return {
        "crop": crop,
        "disease": disease,
        "severity": "Moderate to High",
        "preventive": [
            "Remove infected plant debris and practice crop rotation.",
            "Avoid overhead watering to reduce leaf wetness.",
            "Ensure good spacing and air circulation between plants."
        ],
        "curative": [
            "Isolate and prune heavily affected leaves immediately.",
            "Consult a local agricultural extension officer for crop-specific fungicide or bactericide dosage.",
            "Apply neem oil or a broad-spectrum copper-based spray as an initial protective measure."
        ]
    }

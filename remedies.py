import pandas as pd

REMEDY_DB = {
    "Pepper__bell___Bacterial_spot": {
        "crop": "Bell Pepper",
        "disease": "Bacterial Spot",
        "pathogen": "Bacteria",
        "scientific": "Xanthomonas campestris pv. vesicatoria",
        "severity": "Moderate",
        "symptoms": "Small water-soaked spots turning dark brown/black with yellow halos; leaves may drop early.",
        "preventive": [
            "Use certified disease-free or hot-water treated seeds.",
            "Avoid overhead irrigation; water at the soil base.",
            "Rotate away from peppers and tomatoes for 2-3 years."
        ],
        "organic": [
            "Spray neem oil or Bacillus subtilis bio-fungicide weekly during humid periods.",
            "Sanitize pruning tools with 70% rubbing alcohol between plants."
        ],
        "curative": [
            "Remove and destroy heavily spotted leaves immediately.",
            "Apply fixed copper hydroxide mixed with Mancozeb at 7-10 day intervals.",
            "Avoid handling foliage while leaves are wet."
        ]
    },
    "Pepper__bell___healthy": {
        "crop": "Bell Pepper",
        "disease": "Healthy Leaf",
        "pathogen": "Healthy",
        "scientific": "Capsicum annuum",
        "severity": "None",
        "symptoms": "Uniform deep green leaf surface with no spots, curling, or discoloration.",
        "preventive": [
            "Maintain consistent soil moisture without waterlogging.",
            "Inspect leaf undersides weekly for aphids or early spots."
        ],
        "organic": [
            "Apply compost mulch around the root zone to retain moisture and nutrients."
        ],
        "curative": [
            "No treatment required. Continue regular care."
        ]
    },
    "Potato___Early_blight": {
        "crop": "Potato",
        "disease": "Early Blight",
        "pathogen": "Fungus",
        "scientific": "Alternaria solani",
        "severity": "Moderate",
        "symptoms": "Brown circular lesions with concentric 'target-board' rings, starting on older lower leaves.",
        "preventive": [
            "Use certified seed tubers and rotate crops every 2-3 seasons.",
            "Maintain balanced nitrogen and potassium to keep foliage vigorous.",
            "Clear crop debris after harvest."
        ],
        "organic": [
            "Spray potassium bicarbonate or diluted neem oil early in the morning.",
            "Use Trichoderma-based soil amendments to lower fungal load."
        ],
        "curative": [
            "Prune infected lower leaves to slow spore spread.",
            "Apply Mancozeb or Chlorothalonil fungicide per label dosage."
        ]
    },
    "Potato___Late_blight": {
        "crop": "Potato",
        "disease": "Late Blight",
        "pathogen": "Oomycete",
        "scientific": "Phytophthora infestans",
        "severity": "Critical",
        "symptoms": "Irregular pale-green to dark water-soaked patches with white fuzzy growth underneath in humid weather.",
        "preventive": [
            "Plant resistant varieties and certified disease-free seed tubers.",
            "Hill soil well around stems to shield developing tubers from spores.",
            "Eliminate cull piles and volunteer potato plants."
        ],
        "organic": [
            "Copper oxychloride spray as a protective barrier before cool, wet weather.",
            "Ensure wide spacing for fast canopy drying."
        ],
        "curative": [
            "Remove severely infected plants immediately to halt rapid spread.",
            "Apply systemic fungicide (Metalaxyl + Mancozeb or Cymoxanil + Mancozeb).",
            "Destroy infected foliage before harvest to protect tubers from rot."
        ]
    },
    "Potato___healthy": {
        "crop": "Potato",
        "disease": "Healthy Leaf",
        "pathogen": "Healthy",
        "scientific": "Solanum tuberosum",
        "severity": "None",
        "symptoms": "Clean, vibrant green leaflets with firm texture and no necrotic borders.",
        "preventive": [
            "Ensure well-drained soil and steady irrigation.",
            "Monitor field edges during cool, damp mornings."
        ],
        "organic": [
            "Top-dress with well-rotted farmyard manure or vermicompost."
        ],
        "curative": [
            "No treatment required."
        ]
    },
    "Tomato_Bacterial_spot": {
        "crop": "Tomato",
        "disease": "Bacterial Spot",
        "pathogen": "Bacteria",
        "scientific": "Xanthomonas perforans / vesicatoria",
        "severity": "Moderate",
        "symptoms": "Tiny greasy dark spots (<3 mm) that may merge, causing yellowing edges and scorched leaf tips.",
        "preventive": [
            "Use pathogen-free seeds and stake plants to keep leaves off soil.",
            "Avoid working in the field when plants are wet.",
            "Rotate out of nightshades (tomato, potato, pepper) for 2-3 years."
        ],
        "organic": [
            "Apply copper octanoate soap spray early when spots first appear.",
            "Use drip irrigation plus organic mulch to stop soil splash."
        ],
        "curative": [
            "Prune and bag infected lower foliage (do not compost).",
            "Spray copper hydroxide + Mancozeb every 7-10 days during wet weather."
        ]
    },
    "Tomato_Early_blight": {
        "crop": "Tomato",
        "disease": "Early Blight",
        "pathogen": "Fungus",
        "scientific": "Alternaria solani",
        "severity": "Moderate",
        "symptoms": "Dark brown spots with concentric bullseye rings surrounded by a yellow halo on lower leaves.",
        "preventive": [
            "Mulch heavily beneath plants to block soil-borne spores.",
            "Water at the root zone in the morning instead of overhead.",
            "Practice 2-3 year crop rotation."
        ],
        "organic": [
            "Apply neem oil or Bacillus subtilis bio-fungicide every 7-10 days.",
            "Ensure good airflow by pruning bottom suckers and dense branches."
        ],
        "curative": [
            "Remove infected lower leaves cleanly with sanitized shears.",
            "Apply Mancozeb, Chlorothalonil, or copper-based fungicide."
        ]
    },
    "Tomato_Late_blight": {
        "crop": "Tomato",
        "disease": "Late Blight",
        "pathogen": "Oomycete",
        "scientific": "Phytophthora infestans",
        "severity": "Critical",
        "symptoms": "Large dark greasy/brown blotches spreading fast across leaves and stems; white mildew under leaves.",
        "preventive": [
            "Choose resistant hybrids and maintain wide row spacing.",
            "Avoid evening overhead watering that leaves foliage damp overnight.",
            "Scout plants closely during cool (15-22 C), humid spells."
        ],
        "organic": [
            "Apply protective copper hydroxide sprays prior to rain forecasts."
        ],
        "curative": [
            "Uproot and destroy badly infected plants immediately.",
            "Apply systemic fungicide such as Metalaxyl + Mancozeb or Azoxystrobin.",
            "Inspect neighboring tomato and potato plots daily."
        ]
    },
    "Tomato_Leaf_Mold": {
        "crop": "Tomato",
        "disease": "Leaf Mold",
        "pathogen": "Fungus",
        "scientific": "Passalora fulva",
        "severity": "Moderate",
        "symptoms": "Pale yellow spots on upper leaf surfaces with olive-green to velvety purple mold directly underneath.",
        "preventive": [
            "Reduce humidity below 85% via ventilation (especially in greenhouses/polyhouses).",
            "Space plants generously and avoid wetting foliage.",
            "Grow mold-resistant tomato cultivars."
        ],
        "organic": [
            "Spray potassium bicarbonate or diluted baking soda + mild soap solution.",
            "Use sulfur-based organic dust/spray in severe humidity."
        ],
        "curative": [
            "Remove and dispose of affected lower leaves immediately.",
            "Apply Chlorothalonil, Mancozeb, or Difenoconazole fungicide."
        ]
    },
    "Tomato_Septoria_leaf_spot": {
        "crop": "Tomato",
        "disease": "Septoria Leaf Spot",
        "pathogen": "Fungus",
        "scientific": "Septoria lycopersici",
        "severity": "Moderate",
        "symptoms": "Numerous small circular spots with grayish-white centers and dark brown rims.",
        "preventive": [
            "Remove crop residue at season end and rotate crops.",
            "Stake plants and mulch base to prevent rain splash.",
            "Control nearby horsenettle/nightshade weeds."
        ],
        "organic": [
            "Apply liquid copper soap or sulfur spray every 7 days after heavy rain."
        ],
        "curative": [
            "Strip off heavily spotted bottom leaves to protect upper canopy.",
            "Spray Mancozeb or Chlorothalonil on remaining healthy foliage."
        ]
    },
    "Tomato_Spider_mites_Two_spotted_spider_mite": {
        "crop": "Tomato",
        "disease": "Two-Spotted Spider Mite",
        "pathogen": "Pest (Mite)",
        "scientific": "Tetranychus urticae",
        "severity": "Moderate",
        "symptoms": "Fine yellow/white stippling speckles on leaves, bronzing, and delicate silky webbing on undersides.",
        "preventive": [
            "Keep plants well watered—drought-stressed tomatoes attract mites.",
            "Avoid excessive broad-spectrum insecticides that kill natural predators.",
            "Inspect leaf undersides regularly during hot, dry weather."
        ],
        "organic": [
            "Spray insecticidal soap or 1-2% neem oil directly onto leaf undersides.",
            "Blast foliage undersides with a strong jet of water to dislodge mites.",
            "Introduce predatory mites (Phytoseiulus persimilis) in polyhouses."
        ],
        "curative": [
            "Prune heavily webbed leaves immediately.",
            "Apply selective miticide (Abamectin or Spiromesifen) per label guidance."
        ]
    },
    "Tomato__Target_Spot": {
        "crop": "Tomato",
        "disease": "Target Spot",
        "pathogen": "Fungus",
        "scientific": "Corynespora cassiicola",
        "severity": "Moderate",
        "symptoms": "Small pinpoint brown spots expanding into necrotic ringed lesions that often drop out ('shot-hole').",
        "preventive": [
            "Improve airflow with pruning and wider plant spacing.",
            "Avoid overhead irrigation late in the day.",
            "Remove fallen leaves and rotate away from solanaceous crops."
        ],
        "organic": [
            "Spray neem oil or copper-based organic protectants at first sign of spots."
        ],
        "curative": [
            "Remove infected lower canopy leaves.",
            "Apply Chlorothalonil, Mancozeb, or Azoxystrobin fungicide."
        ]
    },
    "Tomato__Tomato_YellowLeaf__Curl_Virus": {
        "crop": "Tomato",
        "disease": "Yellow Leaf Curl Virus (TYLCV)",
        "pathogen": "Virus",
        "scientific": "Begomovirus (Whitefly-transmitted)",
        "severity": "High",
        "symptoms": "Severe upward curling and cupping of leaves, yellowing between veins, and stunted bushy plant growth.",
        "preventive": [
            "Use TYLCV-resistant varieties and insect-proof seedling netting.",
            "Place yellow sticky traps around plants to monitor and catch whiteflies.",
            "Eliminate surrounding weeds that harbor whiteflies."
        ],
        "organic": [
            "Spray neem oil or insecticidal soap underneath leaves to suppress whitefly vectors.",
            "Use reflective silver mulch to repel incoming whiteflies."
        ],
        "curative": [
            "No chemical cures a plant virus—remove and destroy infected plants early to save healthy ones.",
            "Manage whitefly populations with approved systemic controls (e.g., Imidacloprid/Thiamethoxam as directed)."
        ]
    },
    "Tomato__Tomato_mosaic_virus": {
        "crop": "Tomato",
        "disease": "Tomato Mosaic Virus (ToMV)",
        "pathogen": "Virus",
        "scientific": "Tobamovirus",
        "severity": "High",
        "symptoms": "Mottled light- and dark-green mosaic patterns, twisted or fern-like narrowed leaves, reduced fruit yield.",
        "preventive": [
            "Wash hands thoroughly with soap and water (or milk dip) before handling seedlings.",
            "Use certified virus-free seeds and resistant varieties.",
            "Avoid tobacco products near tomato plants (related tobamoviruses spread by touch)."
        ],
        "organic": [
            "Disinfect tools, stakes, and trays with 10% bleach or 20% nonfat dry milk solution."
        ],
        "curative": [
            "No direct cure exists for viral infections—promptly uproot and bag infected plants.",
            "Never compost infected tomato foliage or reuse contaminated stakes."
        ]
    },
    "Tomato_healthy": {
        "crop": "Tomato",
        "disease": "Healthy Leaf",
        "pathogen": "Healthy",
        "scientific": "Solanum lycopersicum",
        "severity": "None",
        "symptoms": "Lush green compound leaf with uniform color and zero lesions, spots, or curling.",
        "preventive": [
            "Continue balanced NPK nutrition, calcium supply, and consistent base watering.",
            "Inspect lower leaves weekly for early signs of blight or whiteflies."
        ],
        "organic": [
            "Apply organic mulch and occasional compost tea to sustain soil microbes."
        ],
        "curative": [
            "No treatment required. Your tomato plant is healthy!"
        ]
    }
}


def get_remedy(class_name: str) -> dict:
    if class_name in REMEDY_DB:
        return REMEDY_DB[class_name]

    clean = class_name.replace("___", " - ").replace("__", " ").replace("_", " ").strip()
    parts = [p.strip() for p in clean.split("-", 1)]
    crop = parts[0]
    disease = parts[1] if len(parts) > 1 else clean
    is_healthy = "healthy" in disease.lower()

    return {
        "crop": crop,
        "disease": "Healthy Leaf" if is_healthy else disease,
        "pathogen": "Healthy" if is_healthy else "Unknown",
        "scientific": "PlantVillage Class",
        "severity": "None" if is_healthy else "Moderate",
        "symptoms": "Normal healthy leaf." if is_healthy else "Inspect lesion color, texture, and spread.",
        "preventive": ["Maintain balanced watering, airflow, and crop rotation."],
        "organic": ["Apply neem oil as a mild broad-spectrum protectant."] if not is_healthy else ["Maintain compost mulch."],
        "curative": ["No treatment required."] if is_healthy else ["Isolate affected leaves and consult an agriculture officer."]
    }


def get_all_classes_df(class_names: list[str] | None = None) -> pd.DataFrame:
    names = class_names if class_names else list(REMEDY_DB.keys())
    rows = []
    for cname in names:
        info = get_remedy(cname)
        rows.append({
            "Class": cname,
            "Crop": info["crop"],
            "Pathogen": info["pathogen"],
            "Condition": info["disease"],
            "Severity": info["severity"],
            "Count": 1
        })
    return pd.DataFrame(rows)

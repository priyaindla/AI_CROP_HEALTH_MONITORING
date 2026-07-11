"""
recommendations.py
-------------------
A knowledge base mapping predicted class labels to human-readable
diagnosis information: likely cause, recommended treatment, and
preventive measures. Class labels follow the common PlantVillage
dataset naming convention (Crop___Condition) so this file lines up
directly with model/train_model.py.

Extend CROP_KNOWLEDGE_BASE with more crops/diseases as your dataset grows.
"""

CROP_KNOWLEDGE_BASE = {
    "Tomato___healthy": {
        "display_name": "Tomato - Healthy",
        "severity": "none",
        "cause": "No disease detected. Leaf shows normal pigmentation and structure.",
        "treatment": "No treatment required.",
        "prevention": [
            "Maintain consistent watering at the base of the plant.",
            "Ensure 12-18 inches of spacing for airflow.",
            "Rotate crops yearly to avoid soil-borne pathogen buildup.",
        ],
    },
    "Tomato___Early_blight": {
        "display_name": "Tomato - Early Blight",
        "severity": "moderate",
        "cause": "Fungal infection by Alternaria solani, favored by warm, humid conditions and splashing water.",
        "treatment": "Remove and destroy infected leaves; apply a copper-based or chlorothalonil fungicide every 7-10 days.",
        "prevention": [
            "Avoid overhead watering; water at soil level.",
            "Mulch around the base to prevent soil splash onto leaves.",
            "Stake plants to improve air circulation.",
        ],
    },
    "Tomato___Late_blight": {
        "display_name": "Tomato - Late Blight",
        "severity": "severe",
        "cause": "Oomycete pathogen Phytophthora infestans, spreads rapidly in cool, wet weather.",
        "treatment": "Remove infected plants immediately to prevent spread; apply fungicides containing mancozeb or copper compounds.",
        "prevention": [
            "Plant resistant tomato varieties where available.",
            "Avoid working in the field when foliage is wet.",
            "Destroy volunteer potato/tomato plants that can host the pathogen.",
        ],
    },
    "Tomato___Leaf_Mold": {
        "display_name": "Tomato - Leaf Mold",
        "severity": "moderate",
        "cause": "Fungus Passalora fulva, thrives in high humidity (>85%) and poor ventilation, common in greenhouses.",
        "treatment": "Improve ventilation, reduce humidity, and apply a labeled fungicide if the infection is spreading.",
        "prevention": [
            "Space plants for airflow and prune lower leaves.",
            "Use drip irrigation instead of overhead sprinklers.",
            "Ventilate greenhouses/tunnels regularly.",
        ],
    },
    "Potato___Early_blight": {
        "display_name": "Potato - Early Blight",
        "severity": "moderate",
        "cause": "Alternaria solani fungus, often appears on older, lower leaves first, favored by warm temperatures.",
        "treatment": "Apply fungicide (chlorothalonil or azoxystrobin) and remove severely infected foliage.",
        "prevention": [
            "Practice 2-3 year crop rotation with non-solanaceous crops.",
            "Ensure balanced nitrogen fertilization; avoid nitrogen deficiency stress.",
            "Use certified disease-free seed potatoes.",
        ],
    },
    "Potato___Late_blight": {
        "display_name": "Potato - Late Blight",
        "severity": "severe",
        "cause": "Phytophthora infestans (the pathogen behind the Irish Potato Famine), spreads fast in cool, moist weather.",
        "treatment": "Apply systemic fungicides promptly and destroy infected plant material; do not compost.",
        "prevention": [
            "Plant resistant/tolerant varieties.",
            "Hill soil over tubers to reduce spore contact.",
            "Monitor local blight forecasts during wet seasons.",
        ],
    },
    "Potato___healthy": {
        "display_name": "Potato - Healthy",
        "severity": "none",
        "cause": "No disease detected.",
        "treatment": "No treatment required.",
        "prevention": [
            "Maintain consistent soil moisture.",
            "Hill soil periodically to protect developing tubers.",
        ],
    },
    "Corn_(maize)___Common_rust_": {
        "display_name": "Corn (Maize) - Common Rust",
        "severity": "moderate",
        "cause": "Fungus Puccinia sorghi producing reddish-brown pustules on both leaf surfaces.",
        "treatment": "Apply a triazole or strobilurin fungicide if the infection is detected early and is economically significant.",
        "prevention": [
            "Plant rust-resistant hybrid varieties.",
            "Avoid extremely dense planting to improve airflow.",
            "Monitor fields regularly during humid growing seasons.",
        ],
    },
    "Corn_(maize)___healthy": {
        "display_name": "Corn (Maize) - Healthy",
        "severity": "none",
        "cause": "No disease detected.",
        "treatment": "No treatment required.",
        "prevention": [
            "Maintain balanced NPK fertilization.",
            "Scout fields weekly during the growing season.",
        ],
    },
    "Apple___Apple_scab": {
        "display_name": "Apple - Apple Scab",
        "severity": "moderate",
        "cause": "Fungus Venturia inaequalis, infects during cool, wet spring conditions.",
        "treatment": "Apply fungicide sprays (captan or myclobutanil) starting at bud break; remove fallen infected leaves.",
        "prevention": [
            "Rake and destroy fallen leaves each autumn to reduce spore load.",
            "Prune for an open canopy to speed leaf drying.",
            "Choose scab-resistant apple cultivars for new plantings.",
        ],
    },
    "Apple___Black_rot": {
        "display_name": "Apple - Black Rot",
        "severity": "severe",
        "cause": "Fungus Botryosphaeria obtusa, enters through wounds and infects fruit, leaves, and bark.",
        "treatment": "Prune out cankers and mummified fruit; apply fungicide during the growing season.",
        "prevention": [
            "Remove dead wood and mummified fruit promptly.",
            "Avoid mechanical injury to bark and fruit.",
            "Sanitize pruning tools between cuts.",
        ],
    },
    "Apple___healthy": {
        "display_name": "Apple - Healthy",
        "severity": "none",
        "cause": "No disease detected.",
        "treatment": "No treatment required.",
        "prevention": [
            "Maintain a regular pruning and orchard sanitation schedule.",
        ],
    },
    "Grape___Black_rot": {
        "display_name": "Grape - Black Rot",
        "severity": "severe",
        "cause": "Fungus Guignardia bidwellii, favored by warm, wet spring/summer conditions.",
        "treatment": "Apply fungicide from bud break through veraison; remove mummified berries and infected canes.",
        "prevention": [
            "Prune for canopy airflow and sun exposure.",
            "Remove mummified fruit from the vineyard floor.",
            "Choose resistant rootstock/varieties where possible.",
        ],
    },
    "Grape___healthy": {
        "display_name": "Grape - Healthy",
        "severity": "none",
        "cause": "No disease detected.",
        "treatment": "No treatment required.",
        "prevention": [
            "Maintain a consistent canopy management and irrigation schedule.",
        ],
    },
}


DEFAULT_RECOMMENDATION = {
    "display_name": "Unrecognized condition",
    "severity": "unknown",
    "cause": "The model could not confidently match this leaf to a known condition in its training set.",
    "treatment": "Consult a local agricultural extension officer or agronomist for an in-field diagnosis.",
    "prevention": [
        "Photograph the leaf again in good, even daylight without shadows.",
        "Capture both the top and underside of the leaf if symptoms are visible on both.",
    ],
}


def get_recommendation(class_label: str) -> dict:
    return CROP_KNOWLEDGE_BASE.get(class_label, DEFAULT_RECOMMENDATION)
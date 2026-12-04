"""Explicit class-name mapping from PlantDoc folders to the 38 PlantVillage labels."""

from __future__ import annotations

from collections.abc import Iterable

# Explicit label mapping from all 28 PlantDoc train/ folders to PlantVillage labels.
# Two taxonomy assumptions are flagged below and exported via MAPPING_ASSUMPTIONS.
PLANTDOC_TO_PV: dict[str, str] = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    # ASSUMPTION: PlantDoc "Bell_pepper leaf spot" mapped to Pepper,_bell___Bacterial_spot
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    # ASSUMPTION: PlantDoc "Corn leaf blight" mapped to Corn_(maize)___Northern_Leaf_Blight
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}

MAPPING_ASSUMPTIONS: dict[str, str] = {
    "Bell_pepper leaf spot": (
        "ASSUMPTION: mapped generic 'Bell_pepper leaf spot' to "
        "'Pepper,_bell___Bacterial_spot' (closest of the 38 PlantVillage classes)."
    ),
    "Corn leaf blight": (
        "ASSUMPTION: mapped generic 'Corn leaf blight' to "
        "'Corn_(maize)___Northern_Leaf_Blight' (vs Gray_leaf_spot)."
    ),
}


def check_map(pv_labels: Iterable[str]) -> None:
    """Validate that every mapped PlantDoc target is a known PlantVillage label."""
    valid = set(pv_labels)
    if not valid:
        raise ValueError("pv_labels must not be empty.")
    unknown = {
        src: dst for src, dst in sorted(PLANTDOC_TO_PV.items()) if dst not in valid
    }
    if unknown:
        raise ValueError(f"PLANTDOC_TO_PV targets not in pv_labels: {unknown}")


def split_pv_label(pv_label: str) -> tuple[str, str]:
    """Split a PlantVillage label '<crop>___<disease>' into (crop, disease)."""
    if "___" not in pv_label:
        raise ValueError(f"Expected '___' separator in PlantVillage label, got {pv_label!r}.")
    crop, disease = pv_label.split("___", 1)
    return crop, disease

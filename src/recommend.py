"""Map a predicted class name to a disease description and suggested actions.

Class names differ between PlantVillage versions (Tomato_Early_blight,
Tomato___Early_blight, Pepper__bell___Bacterial_spot ...), so matching is done on
the lower-cased letters of the whole name against keywords in recommendations.json.
"""
import json
import re
from pathlib import Path


def load_db(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _clean(s):
    return re.sub(r"\s+", " ", s.replace("_", " ")).strip()


def parse_crop(class_name):
    parts = [p for p in re.split(r"_{2,}", class_name) if p]
    if len(parts) >= 2:
        return _clean(parts[0])
    tokens = [t for t in class_name.split("_") if t]
    return _clean(tokens[0]) if tokens else class_name


def parse_condition(class_name):
    parts = [p for p in re.split(r"_{2,}", class_name) if p]
    if len(parts) >= 2:
        return _clean(parts[-1])
    tokens = [t for t in class_name.split("_") if t]
    return _clean(" ".join(tokens[1:]))


def get_recommendation(class_name, db):
    """Return a dict: crop, name, type, severity, description, actions, prevention."""
    key = re.sub(r"[^a-z]", "", class_name.lower())
    if "healthy" in key:
        entry = db["healthy"]
    else:
        entry = next((e for e in db["conditions"]
                      if any(m in key for m in e["match"])), None)
        if entry is None:
            entry = {**db["default"], "name": parse_condition(class_name)}
    return {"crop": parse_crop(class_name), **entry}

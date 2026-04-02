import joblib
import numpy as np

def inspect_model(path):
    print(f"\n--- Inspecting {path} ---")
    try:
        model = joblib.load(path)
        print(f"Type: {type(model)}")
        if isinstance(model, dict):
            print(f"Keys: {list(model.keys())}")
            if "class_names" in model:
                print(f"Class names: {model['class_names']}")
        elif hasattr(model, "predict"):
            print("Model has predict method")
            if hasattr(model, "classes_"):
                print(f"Classes: {model.classes_}")
        else:
            print(f"Attributes: {dir(model)[:10]}")
    except Exception as e:
        print(f"Error loading model: {e}")

inspect_model("models/pest_model.pkl")
inspect_model("models/loan_model.pkl")

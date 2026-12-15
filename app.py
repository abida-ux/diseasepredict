import json
import joblib
import numpy as np
import gradio as gr
import spaces

model = joblib.load("model.pkl")
with open("symptoms.json") as f:
    symptoms = json.load(f)

@spaces.GPU
def gpu_placeholder():
    return 0

def predict(selected):
    if not selected:
        return {}
    x = np.zeros((1, len(symptoms)))
    for s in selected:
        x[0, symptoms.index(s)] = 1
    probs = model.predict_proba(x)[0]
    top = np.argsort(probs)[::-1][:3]
    return {model.classes_[i]: float(probs[i]) for i in top}

demo = gr.Interface(
    fn=predict,
    inputs=gr.Dropdown(choices=symptoms, multiselect=True, label="Select your symptoms"),
    outputs=gr.Label(num_top_classes=3, label="Most likely conditions"),
    title="Symptom Disease Predictor",
    description="School ML project. Not medical advice. See a doctor for any health concern.",
)

demo.launch()
import json, re, difflib
import joblib
import numpy as np
import gradio as gr
import spaces

model = joblib.load("model.pkl")
with open("symptoms.json") as f:
    symptoms = json.load(f)

lower_map = {s.lower(): s for s in symptoms}
lower_list = list(lower_map.keys())

@spaces.GPU
def gpu_placeholder():
    return 0

def get_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text", "")
    if isinstance(content, list):
        return " ".join(get_text(c) for c in content)
    return ""

def find_symptoms(text):
    text = text.lower()
    found = set()
    for low, orig in lower_map.items():
        if low in text:
            found.add(orig)
    words = re.findall(r"[a-z']+", text)
    for n in (1, 2, 3, 4):
        for i in range(len(words) - n + 1):
            g = " ".join(words[i:i + n])
            if len(g) >= 4:
                for m in difflib.get_close_matches(g, lower_list, n=1, cutoff=0.88):
                    found.add(lower_map[m])
    return found

def chat(message, history):
    found = set()
    for turn in history:
        if isinstance(turn, dict) and turn.get("role") == "user":
            found |= find_symptoms(get_text(turn.get("content")))
    found |= find_symptoms(get_text(message))

    if not found:
        return ("I couldn't spot any symptoms in that. "
                "Try describing them, like: *I have a fever, headache and sore throat*.")

    x = np.zeros((1, len(symptoms)))
    for s in found:
        x[0, symptoms.index(s)] = 1
    probs = model.predict_proba(x)[0]
    top = np.argsort(probs)[::-1][:3]

    reply = "**Symptoms I picked up:** " + ", ".join(sorted(found)) + "\n\n"
    reply += "**Most likely conditions:**\n"
    for i in top:
        reply += f"- {model.classes_[i]} ({probs[i] * 100:.0f}%)\n"
    if len(found) < 3:
        reply += "\nTell me more symptoms for a better prediction."
    reply += "\n\n*School ML project, not medical advice. See a doctor for any health concern.*"
    return reply

demo = gr.ChatInterface(
    fn=chat,
    title="🩺 Symptom Checker",
    description="Describe how you feel and I'll suggest likely conditions. School ML project, not medical advice.",
    examples=[
        "I have a fever and a cough",
        "headache, dizziness and nausea",
        "sharp chest pain and shortness of breath",
    ],
)

demo.launch()
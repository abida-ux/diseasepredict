import json, re, difflib, time
import joblib
import numpy as np
import gradio as gr
import spaces

model = joblib.load("model.pkl")
with open("symptoms.json") as f:
    symptoms = json.load(f)

lower_map = {s.lower(): s for s in symptoms}
lower_list = list(lower_map.keys())

STOP = {"of","in","the","a","an","and","or","to","from","with","my",
        "on","at","for","is","i","have","feel","feeling","like","am"}

SYN = {
    "throwing up": ["vomiting"],
    "puking": ["vomiting"],
    "morning sickness": ["nausea"],
    "loss of appetite": ["decreased appetite", "loss of appetite"],
    "no appetite": ["decreased appetite", "loss of appetite"],
    "stomach ache": ["abdominal pain", "sharp abdominal pain"],
    "tummy": ["abdominal pain", "sharp abdominal pain"],
    "belly pain": ["abdominal pain", "sharp abdominal pain"],
}

def stem(w):
    for suf in ("ing", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    return w

def stems(text):
    return {stem(w) for w in re.findall(r"[a-z']+", text.lower()) if w not in STOP}

sym_stems = {low: stems(low) for low in lower_list}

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
    t = text.lower()
    found = set()
    for phrase, names in SYN.items():
        if phrase in t:
            for n in names:
                if n in lower_map:
                    found.add(lower_map[n])
    for low in lower_list:
        if low in t:
            found.add(lower_map[low])
    ts = stems(t)
    for low, ss in sym_stems.items():
        if ss and ss <= ts:
            found.add(lower_map[low])
    words = re.findall(r"[a-z']+", t)
    for n in (1, 2, 3):
        for i in range(len(words) - n + 1):
            g = " ".join(words[i:i + n])
            if len(g) >= 5:
                for m in difflib.get_close_matches(g, lower_list, n=1, cutoff=0.85):
                    found.add(lower_map[m])
    return found

def build_reply(text, history):
    if text.lower().startswith("search "):
        q = text[7:].strip().lower()
        hits = [s for s in symptoms if q in s.lower()][:25]
        if not hits:
            return f"No symptoms contain '{q}'. Try a shorter word."
        return f"Symptoms I know that contain '{q}':\n- " + "\n- ".join(hits)

    earlier = set()
    for turn in history:
        if isinstance(turn, dict) and turn.get("role") == "user":
            past = get_text(turn.get("content"))
            if not past.lower().startswith("search "):
                earlier |= find_symptoms(past)

    new = find_symptoms(text)
    found = earlier | new

    if not found:
        return ("I couldn't spot any symptoms in that. Try: *I have a fever, "
                "headache and sore throat*. Or type `search cough` to see "
                "which symptoms I know.")

    reply = ""
    if not new:
        reply += ("I couldn't match anything new in that message. Try other "
                  "wording, or type `search` plus a word (like `search pain`).\n\n")

    x = np.zeros((1, len(symptoms)))
    for s in found:
        x[0, symptoms.index(s)] = 1
    probs = model.predict_proba(x)[0]
    top = np.argsort(probs)[::-1][:3]

    reply += "**Symptoms I picked up:** " + ", ".join(sorted(found)) + "\n\n"
    reply += "**Most likely conditions:**\n"
    for i in top:
        reply += f"- {model.classes_[i]} ({probs[i] * 100:.0f}%)\n"
    if len(found) < 3:
        reply += "\nTell me more symptoms for a better prediction."
    reply += "\n\n*School ML project, not medical advice. See a doctor for any health concern.*"
    return reply

def chat(message, history):
    text = get_text(message).strip()

    # loader: animated dots
    for i in range(6):
        yield "🩺 Analyzing your symptoms" + "." * (i % 3 + 1)
        time.sleep(0.25)

    reply = build_reply(text, history)

    # stream the answer in word by word
    out = ""
    for word in reply.split(" "):
        out += word + " "
        yield out
        time.sleep(0.03)

CSS = """
.gradio-container {max-width: 760px !important; margin: auto !important;}
h1 {text-align: center; color: #0f766e;}
"""

theme = gr.themes.Soft(primary_hue="teal", secondary_hue="emerald")

demo = gr.ChatInterface(
    fn=chat,
    title="🩺 Symptom Checker",
    description="Describe how you feel and I'll suggest likely conditions. Type `search pain` to see symptoms I know. School ML project, not medical advice.",
    examples=[
        "I have a fever and a cough",
        "headache, dizziness and nausea",
        "search testicle",
    ],
)

try:
    demo.launch(theme=theme, css=CSS)
except TypeError:
    demo.launch()            if len(g) >= 4:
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
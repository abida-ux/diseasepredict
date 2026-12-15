import json, re, difflib, time
import joblib
import numpy as np
import gradio as gr
import spaces

model = joblib.load("model.pkl")
with open("symptoms.json") as f:
    symptoms = json.load(f)

try:
    with open("disease_symptoms.json") as f:
        disease_info = json.load(f)
except Exception:
    disease_info = {}
disease_lower = {d.lower(): d for d in disease_info}

lower_map = {s.lower(): s for s in symptoms}
lower_list = list(lower_map.keys())
single_list = [l for l in lower_list if " " not in l]

STOP = {"of","in","the","a","an","and","or","to","from","with","my",
        "on","at","for","is","i","have","feel","feeling","like","am"}
QUESTION_WORDS = {"what","why","how","when","who","can","does","do","is","are","which"}
GREETINGS = {"hi","hello","hey","hola","yo","sup","howdy","greetings","habari","jambo"}
THANKS = {"thanks","thank","thx","asante"}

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

INTRO = ("I'm a symptom checker built for a school AI project. Tell me what "
         "you're feeling, like *I have a fever and a headache*, and I'll "
         "suggest likely conditions.\n\n"
         "You can also type:\n"
         "- `symptoms of malaria` to see a condition's common symptoms\n"
         "- `search pain` to see which symptoms I know")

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
    for w in re.findall(r"[a-z']+", t):
        if w in STOP or len(w) < 6:
            continue
        for m in difflib.get_close_matches(w, single_list, n=1, cutoff=0.85):
            found.add(lower_map[m])
    return found

def is_question(text):
    words = text.lower().split()
    return text.strip().endswith("?") or (words and words[0] in QUESTION_WORDS)

def disease_lookup(text):
    t = text.lower().strip().rstrip("?!. ")
    m = (re.search(r"(?:symptoms|signs)\s+(?:of|for)\s+(.+)$", t)
         or re.match(r"info\s+(.+)$", t))
    if not m:
        return None
    q = m.group(1).strip()
    if not disease_lower:
        return "I don't have condition details loaded yet."
    hits = [d for d in disease_lower if q in d][:2]
    if not hits:
        hits = difflib.get_close_matches(q, list(disease_lower), n=2, cutoff=0.6)
    if not hits:
        return (f"I couldn't find '{q}' among the {len(disease_lower)} conditions "
                "in my dataset. I only know the diseases in my training data.")
    out = ""
    for h in hits:
        name = disease_lower[h]
        out += f"**Common symptoms of {name}:**\n"
        for s, v in disease_info[name]:
            out += f"- {s} ({v * 100:.0f}% of cases)\n"
        out += "\n"
    out += "*From the training dataset, not medical advice. See a doctor for any health concern.*"
    return out

def build_reply(text, history):
    low = text.lower().strip()
    words = re.findall(r"[a-z']+", low)

    if low.startswith("search "):
        q = low[7:].strip()
        hits = [s for s in symptoms if q in s.lower()][:25]
        if not hits:
            return f"No symptoms contain '{q}'. Try a shorter word."
        return f"Symptoms I know that contain '{q}':\n- " + "\n- ".join(hits)

    looked = disease_lookup(text)
    if looked:
        return looked

    if low in ("help", "menu") or "what can you do" in low or "who are you" in low:
        return INTRO

    earlier = set()
    for turn in history:
        if isinstance(turn, dict) and turn.get("role") == "user":
            past = get_text(turn.get("content"))
            if not past.lower().startswith("search "):
                earlier |= find_symptoms(past)

    new = find_symptoms(text)
    found = earlier | new

    if not new:
        if words and words[0] in GREETINGS or low.startswith("good morning") \
                or low.startswith("good afternoon") or low.startswith("good evening"):
            return "👋 Hello! " + INTRO
        if words and words[0] in THANKS:
            return "You're welcome! Stay healthy 💚 Tell me more symptoms any time."
        if is_question(text):
            msg = ("I can only check symptoms or look up a condition's symptoms. "
                   "Try *I have a fever and a headache* or `symptoms of malaria`.")
        else:
            msg = ("I couldn't match any new symptoms in that. Try other "
                   "wording, or type `search pain` to see which symptoms I know.")
        if found:
            msg += "\n\nSymptoms I'm tracking so far: " + ", ".join(sorted(found)) + "."
        return msg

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

def chat(message, history):
    text = get_text(message).strip()

    for i in range(6):
        yield "🩺 Analyzing" + "." * (i % 3 + 1)
        time.sleep(0.25)

    reply = build_reply(text, history)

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
    description="Describe how you feel, or type `symptoms of malaria` to look up a condition. School ML project, not medical advice.",
    examples=[
        "Hello",
        "I have a fever and a cough",
        "symptoms of pregnancy",
    ],
)

try:
    demo.launch(theme=theme, css=CSS)
except TypeError:
    demo.launch()
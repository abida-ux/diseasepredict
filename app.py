import json
import re
import difflib
import time
from pathlib import Path

import joblib
import numpy as np
import gradio as gr
import spaces


# ==========================================
# 1. LOAD MODEL AND DATASETS
# ==========================================

BASE_DIR = Path(__file__).parent

model = joblib.load(BASE_DIR / "model.pkl")

with open(BASE_DIR / "symptoms.json", "r", encoding="utf-8") as f:
    symptoms = json.load(f)

try:
    with open(BASE_DIR / "disease_symptoms.json", "r", encoding="utf-8") as f:
        disease_info = json.load(f)
except FileNotFoundError:
    disease_info = {}

disease_lower = {d.lower(): d for d in disease_info}

lower_map = {s.lower(): s for s in symptoms}
lower_list = list(lower_map.keys())
single_list = [s for s in lower_list if " " not in s]


# ==========================================
# 2. SYMPTOM VOCABULARY
# ==========================================

STOP = {
    "of", "in", "the", "a", "an", "and", "or", "to",
    "from", "with", "my", "on", "at", "for", "is",
    "i", "have", "feel", "feeling", "like", "am"
}

QUESTION_WORDS = {
    "what", "why", "how", "when", "who",
    "can", "does", "do", "is", "are", "which"
}

GREETINGS = {
    "hi", "hello", "hey", "hola", "yo",
    "sup", "howdy", "greetings", "habari", "jambo"
}

THANKS = {"thanks", "thank", "thx", "asante"}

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

INTRO = (
    "I'm a symptom checker built for a school AI project. "
    "Tell me what you're feeling, like *I have a fever and a headache*, "
    "and I'll suggest possible conditions.\n\n"
    "You can also type:\n"
    "- `symptoms of malaria` to see a condition's common symptoms\n"
    "- `search pain` to see which symptoms I know"
)


# ==========================================
# 3. SYMPTOM PROCESSING
# ==========================================

def stem(word):
    for suffix in ("ing", "ed", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[:-len(suffix)]
    return word


def stems(text):
    return {
        stem(word)
        for word in re.findall(r"[a-z']+", text.lower())
        if word not in STOP
    }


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
        return " ".join(get_text(item) for item in content)

    return ""


def find_symptoms(text):
    lowered_text = text.lower()
    found = set()

    # Synonym matching
    for phrase, names in SYN.items():
        if phrase in lowered_text:
            for name in names:
                if name in lower_map:
                    found.add(lower_map[name])

    # Exact symptom matching
    for low in lower_list:
        if low in lowered_text:
            found.add(lower_map[low])

    # Stem matching
    text_stems = stems(lowered_text)

    for low, symptom_stems in sym_stems.items():
        if symptom_stems and symptom_stems <= text_stems:
            found.add(lower_map[low])

    # Fuzzy matching
    for word in re.findall(r"[a-z']+", lowered_text):
        if word in STOP or len(word) < 6:
            continue

        matches = difflib.get_close_matches(
            word, single_list, n=1, cutoff=0.85
        )

        for match in matches:
            found.add(lower_map[match])

    return found


def is_question(text):
    words = text.lower().split()

    return text.strip().endswith("?") or (
        bool(words) and words[0] in QUESTION_WORDS
    )


# ==========================================
# 4. DISEASE INFORMATION LOOKUP
# ==========================================

def disease_lookup(text):
    lowered_text = text.lower().strip().rstrip("?!. ")

    match = (
        re.search(
            r"(?:symptoms|signs)\s+(?:of|for)\s+(.+)$",
            lowered_text
        )
        or re.match(r"info\s+(.+)$", lowered_text)
    )

    if not match:
        return None

    query = match.group(1).strip()

    if not disease_lower:
        return "I don't have condition details loaded yet."

    hits = [
        disease for disease in disease_lower
        if query in disease
    ][:2]

    if not hits:
        hits = difflib.get_close_matches(
            query, list(disease_lower), n=2, cutoff=0.6
        )

    if not hits:
        return (
            f"I couldn't find '{query}' among the "
            f"{len(disease_lower)} conditions in my dataset. "
            "I only know the diseases in my training data."
        )

    reply = ""

    for hit in hits:
        disease_name = disease_lower[hit]

        reply += f"**Common symptoms of {disease_name}:**\n"

        for symptom, percentage in disease_info[disease_name]:
            reply += f"- {symptom} ({percentage * 100:.0f}% of cases)\n"

        reply += "\n"

    reply += (
        "*From the training dataset, not medical advice. "
        "See a doctor for any health concern.*"
    )

    return reply


# ==========================================
# 5. ML PREDICTION AND RESPONSE LOGIC
# ==========================================

def build_reply(text, history):
    lowered_text = text.lower().strip()
    words = re.findall(r"[a-z']+", lowered_text)

    # Search known symptoms
    if lowered_text.startswith("search "):
        query = lowered_text[7:].strip()

        hits = [
            symptom for symptom in symptoms
            if query in symptom.lower()
        ][:25]

        if not hits:
            return f"No symptoms contain '{query}'. Try a shorter word."

        return (
            f"Symptoms I know that contain '{query}':\n- "
            + "\n- ".join(hits)
        )

    # Disease lookup
    lookup_reply = disease_lookup(text)

    if lookup_reply:
        return lookup_reply

    # Help menu
    if (
        lowered_text in ("help", "menu")
        or "what can you do" in lowered_text
        or "who are you" in lowered_text
    ):
        return INTRO

    # Collect previous symptoms
    earlier_symptoms = set()

    for turn in history or []:
        if isinstance(turn, dict) and turn.get("role") == "user":
            past_text = get_text(turn.get("content"))

            if not past_text.lower().startswith("search "):
                earlier_symptoms |= find_symptoms(past_text)

    # Detect current symptoms
    new_symptoms = find_symptoms(text)
    found_symptoms = earlier_symptoms | new_symptoms

    # No new symptoms
    if not new_symptoms:

        if (
            (words and words[0] in GREETINGS)
            or lowered_text.startswith("good morning")
            or lowered_text.startswith("good afternoon")
            or lowered_text.startswith("good evening")
        ):
            return "Hello! " + INTRO

        if words and words[0] in THANKS:
            return (
                "You're welcome! Stay healthy. "
                "Tell me more symptoms any time."
            )

        if is_question(text):
            reply = (
                "I can only check symptoms or look up a condition's symptoms. "
                "Try *I have a fever and a headache* or `symptoms of malaria`."
            )
        else:
            reply = (
                "I couldn't match any new symptoms in that. "
                "Try other wording, or type `search pain` to see which "
                "symptoms I know."
            )

        if found_symptoms:
            reply += (
                "\n\nSymptoms I'm tracking so far: "
                + ", ".join(sorted(found_symptoms))
                + "."
            )

        return reply

    # Prepare model input
    model_input = np.zeros((1, len(symptoms)))

    for symptom in found_symptoms:
        model_input[0, symptoms.index(symptom)] = 1

    # Predict conditions
    probabilities = model.predict_proba(model_input)[0]

    top_predictions = np.argsort(probabilities)[::-1][:3]

    reply = (
        "**Symptoms I picked up:** "
        + ", ".join(sorted(found_symptoms))
        + "\n\n"
    )

    reply += "**Most likely conditions:**\n"

    for index in top_predictions:
        reply += (
            f"- {model.classes_[index]} "
            f"({probabilities[index] * 100:.0f}%)\n"
        )

    if len(found_symptoms) < 3:
        reply += "\nTell me more symptoms for a better prediction."

    reply += (
        "\n\n*School ML project, not medical advice. "
        "See a doctor for any health concern.*"
    )

    return reply


# ==========================================
# 6. CHAT FUNCTION
# ==========================================

def chat(message, history):
    text = get_text(message).strip()
    history = history or []

    if not text:
        yield ""
        return

    for index in range(6):
        yield "Analyzing" + "." * (index % 3 + 1)
        time.sleep(0.25)

    reply = build_reply(text, history)

    output = ""

    for word in reply.split(" "):
        output += word + " "
        yield output
        time.sleep(0.02)


# ==========================================
# 7. LOAD EXTERNAL CSS
# ==========================================

CSS_PATH = BASE_DIR / "style.css"

if not CSS_PATH.exists():
    raise FileNotFoundError(
        "style.css was not found. Make sure it is in the same folder as app.py."
    )

CSS = CSS_PATH.read_text(encoding="utf-8")


# ==========================================
# 8. GRADIO THEME
# Gradio 6: theme and CSS go into launch()
# ==========================================

theme = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="yellow",
    neutral_hue="stone",
    font=["DM Sans", "sans-serif"],
    font_mono=["monospace"]
)


# ==========================================
# 9. CHAT RESPONSE HANDLER
# Gradio 6 uses message dictionaries by default.
# Do not pass type="messages" to gr.Chatbot().
# ==========================================

def respond(message, history):
    history = history or []

    if not message or not message.strip():
        yield history
        return

    updated_history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": ""}
    ]

    for answer in chat(message, history):
        updated_history[-1]["content"] = answer
        yield updated_history


# ==========================================
# 10. BUILD INTERFACE
# ==========================================

with gr.Blocks(title="Symptom Checker") as demo:

    gr.HTML("""
        <div class="top-strip">
            <span class="top-blue"></span>
            <span class="top-red"></span>
            <span class="top-yellow"></span>
            <span class="top-green"></span>
        </div>

        <div class="brand-row">
            <div class="brand">
                <span class="brand-icon">
                    <span class="b">&lt;</span><span class="r">/</span><span class="g">&gt;</span>
                </span>
                <span>Symptom Checker</span>
            </div>

            <div class="status-pill">STUDENT AI PROJECT</div>
        </div>

        <div class="hero">
            <div class="hero-label">YOUR HEALTH, UNDERSTOOD</div>

            <h1>
                <span class="blue">Symptom</span><br>
                <span class="red">Checker</span>
            </h1>

            <div class="hero-description">
                A simple way to explore what your symptoms might mean.
            </div>
        </div>
    """)

    with gr.Column(elem_classes=["chat-card"]):

        gr.HTML("""
            <div class="section-heading">
                Let's talk about how you feel.
            </div>

            <div class="section-subtitle">
                Describe your symptoms below.
                I'll help you explore possible conditions.
            </div>

            <div class="welcome-panel">
                <div class="welcome-icon">+</div>
                <div>
                    <strong>Welcome to Symptom Checker</strong>
                    <p>
                        Tell me what you're experiencing.
                        You can mention one symptom or several.
                    </p>
                </div>
            </div>
        """)

        # Gradio 6 compatibility:
        # No type="messages" parameter.
        chatbot = gr.Chatbot(
            height=380,
            elem_id="chat-window",
            show_label=False,
            placeholder="Your conversation will appear here."
        )

        with gr.Row(equal_height=True):

            msg = gr.Textbox(
                placeholder="Describe how you are feeling...",
                show_label=False,
                lines=2,
                max_lines=4,
                scale=8,
                elem_id="message-box",
                container=False
            )

            send = gr.Button(
                "Send ↑",
                elem_id="send-btn",
                scale=2
            )

        clear = gr.Button(
            "Clear conversation",
            elem_id="clear-btn"
        )

        gr.HTML('<div class="try-label">TRY ASKING</div>')

        examples = [
            "I have a fever and a headache",
            "I am experiencing stomach pain",
            "symptoms of malaria",
            "I have a cough"
        ]

        with gr.Row():

            gr.Button(
                examples[0],
                size="sm",
                elem_classes=["prompt-btn"]
            ).click(lambda: examples[0], outputs=msg)

            gr.Button(
                examples[1],
                size="sm",
                elem_classes=["prompt-btn"]
            ).click(lambda: examples[1], outputs=msg)

        with gr.Row():

            gr.Button(
                examples[2],
                size="sm",
                elem_classes=["prompt-btn"]
            ).click(lambda: examples[2], outputs=msg)

            gr.Button(
                examples[3],
                size="sm",
                elem_classes=["prompt-btn"]
            ).click(lambda: examples[3], outputs=msg)

    gr.HTML("""
        <div class="info-grid">
            <div class="info-item">
                <strong>01 · DESCRIBE</strong>
                <span>Tell us how you feel.</span>
            </div>

            <div class="info-item">
                <strong>02 · EXPLORE</strong>
                <span>See possible conditions.</span>
            </div>

            <div class="info-item">
                <strong>03 · LEARN</strong>
                <span>Understand your symptoms.</span>
            </div>
        </div>

        <div class="disclaimer">
            Educational project only. Predictions are not medical diagnoses.
            Always consult a qualified healthcare professional for medical advice.
        </div>
    """)

    # Event handlers

    msg.submit(
        respond,
        inputs=[msg, chatbot],
        outputs=chatbot
    ).then(
        lambda: "",
        outputs=msg
    )

    send.click(
        respond,
        inputs=[msg, chatbot],
        outputs=chatbot
    ).then(
        lambda: "",
        outputs=msg
    )

    clear.click(
        lambda: ([], ""),
        outputs=[chatbot, msg]
    )


# ==========================================
# 11. LAUNCH
# Gradio 6: theme and CSS belong here.
# ==========================================

demo.queue().launch(
    theme=theme,
    css=CSS
)

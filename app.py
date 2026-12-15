import json
import re
import difflib
import time

import joblib
import numpy as np
import gradio as gr
import spaces


# ==========================================
# 1. LOAD MODEL AND DATASETS
# ==========================================

model = joblib.load("model.pkl")

with open("symptoms.json", "r") as f:
    symptoms = json.load(f)

try:
    with open("disease_symptoms.json", "r") as f:
        disease_info = json.load(f)
except Exception:
    disease_info = {}

disease_lower = {d.lower(): d for d in disease_info}

lower_map = {s.lower(): s for s in symptoms}
lower_list = list(lower_map.keys())
single_list = [s for s in lower_list if " " not in s]


# ==========================================
# 2. SYMPTOM VOCABULARY
# ==========================================

STOP = {
    "of", "in", "the", "a", "an", "and", "or",
    "to", "from", "with", "my", "on", "at",
    "for", "is", "i", "have", "feel", "feeling",
    "like", "am"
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

def stem(w):
    for suf in ("ing", "ed", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    return w


def stems(text):
    return {
        stem(w)
        for w in re.findall(r"[a-z']+", text.lower())
        if w not in STOP
    }


sym_stems = {
    low: stems(low)
    for low in lower_list
}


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

        for m in difflib.get_close_matches(
            w, single_list, n=1, cutoff=0.85
        ):
            found.add(lower_map[m])

    return found


def is_question(text):

    words = text.lower().split()

    return (
        text.strip().endswith("?")
        or (words and words[0] in QUESTION_WORDS)
    )


# ==========================================
# 4. DISEASE LOOKUP
# ==========================================

def disease_lookup(text):

    t = text.lower().strip().rstrip("?!. ")

    m = (
        re.search(
            r"(?:symptoms|signs)\s+(?:of|for)\s+(.+)$",
            t
        )
        or re.match(r"info\s+(.+)$", t)
    )

    if not m:
        return None

    q = m.group(1).strip()

    if not disease_lower:
        return "I don't have condition details loaded yet."

    hits = [d for d in disease_lower if q in d][:2]

    if not hits:
        hits = difflib.get_close_matches(
            q, list(disease_lower), n=2, cutoff=0.6
        )

    if not hits:
        return (
            f"I couldn't find '{q}' among the "
            f"{len(disease_lower)} conditions in my dataset."
        )

    out = ""

    for h in hits:

        name = disease_lower[h]

        out += f"**Common symptoms of {name}:**\n"

        for s, v in disease_info[name]:
            out += f"- {s} ({v * 100:.0f}% of cases)\n"

        out += "\n"

    out += (
        "*From the training dataset, not medical advice. "
        "See a doctor for any health concern.*"
    )

    return out


# ==========================================
# 5. ML PREDICTION ENGINE
# ==========================================

def build_reply(text, history):

    low = text.lower().strip()
    words = re.findall(r"[a-z']+", low)

    if low.startswith("search "):

        q = low[7:].strip()

        hits = [
            s for s in symptoms
            if q in s.lower()
        ][:25]

        if not hits:
            return f"No symptoms contain '{q}'. Try a shorter word."

        return (
            f"Symptoms I know that contain '{q}':\n- "
            + "\n- ".join(hits)
        )

    looked = disease_lookup(text)

    if looked:
        return looked

    if (
        low in ("help", "menu")
        or "what can you do" in low
        or "who are you" in low
    ):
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

        if (
            (words and words[0] in GREETINGS)
            or low.startswith("good morning")
            or low.startswith("good afternoon")
            or low.startswith("good evening")
        ):
            return "Hello! " + INTRO

        if words and words[0] in THANKS:
            return "You're welcome! Stay healthy. Tell me more symptoms any time."

        if is_question(text):
            msg = (
                "I can only check symptoms or look up a condition's symptoms. "
                "Try *I have a fever and a headache* or `symptoms of malaria`."
            )
        else:
            msg = (
                "I couldn't match any new symptoms in that. "
                "Try other wording, or type `search pain`."
            )

        if found:
            msg += (
                "\n\nSymptoms I'm tracking so far: "
                + ", ".join(sorted(found)) + "."
            )

        return msg

    x = np.zeros((1, len(symptoms)))

    for s in found:
        x[0, symptoms.index(s)] = 1

    probs = model.predict_proba(x)[0]
    top = np.argsort(probs)[::-1][:3]

    reply = (
        "**Symptoms I picked up:** "
        + ", ".join(sorted(found))
        + "\n\n"
    )

    reply += "**Most likely conditions:**\n"

    for i in top:
        reply += (
            f"- {model.classes_[i]} "
            f"({probs[i] * 100:.0f}%)\n"
        )

    if len(found) < 3:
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

    for i in range(6):
        yield "Analyzing" + "." * (i % 3 + 1)
        time.sleep(0.25)

    reply = build_reply(text, history)

    out = ""

    for word in reply.split(" "):
        out += word + " "
        yield out
        time.sleep(0.02)


# ==========================================
# 7. RESPONSIVE DESIGN
# ==========================================

CSS = """

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800;900&family=DM+Serif+Display&display=swap');

:root {
    --cream: #FFF9E9;
    --white: #FFFFFF;
    --ink: #252525;
    --muted: #77736B;
    --blue: #4285F4;
    --red: #EA4335;
    --yellow: #FABB05;
    --green: #34A853;
    --line: #E9E2D2;
}

/* GLOBAL RESET */

* {
    box-sizing: border-box !important;
}

html, body {
    margin: 0 !important;
    padding: 0 !important;
    width: 100% !important;
    max-width: 100% !important;
    overflow-x: hidden !important;
    background: var(--cream) !important;
}

.gradio-container {
    width: 100% !important;
    max-width: 760px !important;
    min-width: 0 !important;
    margin: 0 auto !important;
    padding: 16px !important;
    background: var(--cream) !important;
    color: var(--ink) !important;
    font-family: 'DM Sans', sans-serif !important;
    overflow-x: hidden !important;
}

/* FORCE TEXT CONTRAST */

.gradio-container,
.gradio-container p,
.gradio-container h1,
.gradio-container h2,
.gradio-container h3,
.gradio-container label {
    color: var(--ink) !important;
}

/* HIDE FOOTER */

footer {
    display: none !important;
}

/* TOP GOOGLE COLOUR STRIP */

.top-strip {
    width: 100%;
    height: 7px;
    display: flex;
    border-radius: 10px;
    overflow: hidden;
    margin-bottom: 25px;
}

.top-strip span {
    width: 25%;
}

.top-blue { background: var(--blue); }
.top-red { background: var(--red); }
.top-yellow { background: var(--yellow); }
.top-green { background: var(--green); }

/* BRAND */

.brand-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    width: 100%;
    margin-bottom: 35px;
}

.brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 18px;
    font-weight: 800;
    color: var(--ink) !important;
}

.brand-icon {
    font-size: 27px;
    font-weight: 900;
    letter-spacing: -5px;
}

.brand-icon .b { color: var(--blue); }
.brand-icon .r { color: var(--red); }
.brand-icon .g { color: var(--green); }

.status-pill {
    background: #FFF0B9;
    color: #795900 !important;
    padding: 8px 12px;
    border-radius: 30px;
    font-size: 10px;
    font-weight: 800;
    white-space: nowrap;
}

/* HERO */

.hero {
    width: 100%;
    text-align: center;
    padding: 15px 5px 30px;
}

.hero-label {
    display: inline-block;
    background: var(--yellow);
    color: var(--ink) !important;
    padding: 10px 20px;
    border-radius: 30px;
    font-size: 11px;
    font-weight: 800;
    box-shadow: 0 3px 0 #D9A500;
}

.hero h1 {
    font-family: 'DM Sans', sans-serif !important;
    font-size: clamp(40px, 9vw, 64px);
    font-weight: 900 !important;
    line-height: 1.05;
    letter-spacing: -2px;
    margin: 24px 0 12px;
    color: var(--ink) !important;
}

.hero h1 .blue { color: var(--blue) !important; }
.hero h1 .red { color: var(--red) !important; }

.hero-description {
    font-family: 'DM Serif Display', serif;
    font-size: 16px;
    line-height: 1.6;
    color: var(--muted) !important;
}

/* MAIN CARD */

.chat-card {
    width: 100% !important;
    min-width: 0 !important;
    background: var(--white) !important;
    border: 1px solid var(--line) !important;
    border-radius: 23px !important;
    padding: 20px !important;
    box-shadow: 0 8px 25px rgba(65,52,25,0.06);
    margin-bottom: 22px !important;
}

/* CARD HEADING */

.section-heading {
    color: var(--ink) !important;
    font-size: 22px;
    font-weight: 800;
    line-height: 1.3;
    margin-bottom: 7px;
}

.section-subtitle {
    color: var(--muted) !important;
    font-family: 'DM Serif Display', serif;
    font-size: 14px;
    line-height: 1.6;
    margin-bottom: 18px;
}

/* WELCOME PANEL */

.welcome-panel {
    background: #FFFCF4;
    border: 1px solid var(--line);
    border-radius: 17px;
    padding: 17px;
    display: flex;
    align-items: center;
    gap: 13px;
    margin-bottom: 15px;
}

.welcome-icon {
    width: 44px;
    height: 44px;
    min-width: 44px;
    background: #EAF2FF;
    border-radius: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 22px;
}

.welcome-panel strong {
    display: block;
    font-size: 14px;
    color: var(--ink);
    margin-bottom: 4px;
}

.welcome-panel p {
    margin: 0;
    font-size: 12px;
    line-height: 1.5;
    color: var(--muted) !important;
}

/* CHATBOT */

#chat-window {
    width: 100% !important;
    min-width: 0 !important;
    background: #FFFCF4 !important;
    border: 1px solid var(--line) !important;
    border-radius: 17px !important;
    overflow: hidden !important;
    padding: 8px !important;
}

/* CHAT MESSAGE TEXT */

#chat-window .message {
    border-radius: 15px !important;
    font-size: 14px !important;
    line-height: 1.65 !important;
    overflow-wrap: anywhere !important;
}

/* INPUT AREA */

#message-box {
    width: 100% !important;
    min-width: 0 !important;
}

#message-box textarea {
    background: #FFFFFF !important;
    color: var(--ink) !important;
    border: 1px solid #DAD5C9 !important;
    border-radius: 14px !important;
    padding: 14px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 14px !important;
    box-shadow: none !important;
}

#message-box textarea::placeholder {
    color: #99938A !important;
    opacity: 1 !important;
}

#message-box textarea:focus {
    border: 2px solid var(--blue) !important;
    outline: none !important;
}

/* SEND BUTTON */

#send-btn {
    background: var(--blue) !important;
    color: white !important;
    border: none !important;
    border-radius: 13px !important;
    font-size: 14px !important;
    font-weight: 800 !important;
    min-height: 48px !important;
}

#send-btn:hover {
    background: #2869D8 !important;
}

/* CLEAR BUTTON */

#clear-btn {
    width: 100% !important;
    background: #F4F1E9 !important;
    color: var(--ink) !important;
    border: 1px solid var(--line) !important;
    border-radius: 13px !important;
    min-height: 44px !important;
    font-weight: 700 !important;
}

/* EXAMPLES */

.prompt-btn {
    background: #F5F8FF !important;
    color: #2869B8 !important;
    border: 1px solid #D8E6FF !important;
    border-radius: 12px !important;
    font-size: 12px !important;
    min-width: 0 !important;
}

.prompt-btn:hover {
    background: #EAF2FF !important;
}

/* SECTION LABEL */

.try-label {
    font-size: 12px;
    font-weight: 800;
    color: var(--ink);
    margin: 20px 0 10px;
}

/* INFORMATION CARDS */

.info-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    width: 100%;
    margin-top: 18px;
}

.info-item {
    min-width: 0;
    background: #FFFCF4;
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 15px 8px;
    text-align: center;
}

.info-item strong {
    display: block;
    font-size: 12px;
    color: var(--ink) !important;
    margin-bottom: 5px;
}

.info-item span {
    display: block;
    font-size: 10px;
    line-height: 1.5;
    color: var(--muted) !important;
}

/* DISCLAIMER */

.disclaimer {
    text-align: center;
    color: var(--muted) !important;
    font-size: 11px;
    line-height: 1.7;
    padding: 20px 5px;
    font-family: 'DM Serif Display', serif;
}

/* MOBILE */

@media (max-width: 600px) {

    .gradio-container {
        padding: 12px !important;
    }

    .brand {
        font-size: 15px;
    }

    .status-pill {
        font-size: 9px;
        padding: 7px 9px;
    }

    .hero h1 {
        font-size: 43px;
        letter-spacing: -2px;
    }

    .chat-card {
        padding: 15px !important;
        border-radius: 19px !important;
    }

    .section-heading {
        font-size: 20px;
    }

    .info-grid {
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 7px;
    }

    .info-item {
        padding: 13px 5px;
    }

    .info-item strong {
        font-size: 10px;
    }

    .info-item span {
        font-size: 9px;
    }
}

"""


# ==========================================
# 8. THEME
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
# ==========================================

def respond(message, history):

    history = history or []

    if not message or not message.strip():
        yield history
        return

    updated = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": ""}
    ]

    for answer in chat(message, history):
        updated[-1]["content"] = answer
        yield updated


# ==========================================
# 10. BUILD INTERFACE
# ==========================================

with gr.Blocks(
    theme=theme,
    css=CSS,
    title="Symptom Checker"
) as demo:

    # HEADER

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
                Symptom Checker
            </div>

            <div class="status-pill">
                STUDENT AI PROJECT
            </div>

        </div>

        <div class="hero">

            <div class="hero-label">
                YOUR HEALTH, UNDERSTOOD
            </div>

            <h1>
                <span class="blue">Symptom</span><br>
                <span class="red">Checker</span>
            </h1>

            <div class="hero-description">
                A simple way to explore what your symptoms might mean.
            </div>

        </div>
    """)

    # MAIN CHAT CARD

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

                <div class="welcome-icon">🩺</div>

                <div>
                    <strong>Welcome to Symptom Checker</strong>

                    <p>
                        Tell me what you're experiencing.
                        You can mention one symptom or several.
                    </p>
                </div>

            </div>
        """)

        # IMPORTANT:
        # No HTML placeholder inside Chatbot.
        # This prevents Gradio from displaying raw HTML as code.

        chatbot = gr.Chatbot(
            type="messages",
            height=380,
            elem_id="chat-window",
            show_label=False,
            placeholder="Your conversation will appear here."
        )

        # MESSAGE INPUT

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

        # CLEAR CONVERSATION

        clear = gr.Button(
            "Clear conversation",
            elem_id="clear-btn"
        )

        # EXAMPLE PROMPTS

        gr.HTML("""
            <div class="try-label">
                TRY ASKING
            </div>
        """)

        examples = [
            "I have a fever and a headache",
            "I am experiencing stomach pain",
            "symptoms of malaria",
            "I have a cough"
        ]

        with gr.Row():

            for example in examples:

                gr.Button(
                    example,
                    size="sm",
                    elem_classes=["prompt-btn"]
                ).click(
                    lambda x=example: x,
                    outputs=msg
                )
                # INFORMATION SECTION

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
    # ======================================
    # EVENT HANDLERS
    # ======================================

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
# ==========================================
demo.queue().launch()
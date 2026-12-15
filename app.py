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

# ==========================================
# SYMPTOM CHECKER - CUSTOM UI
# ==========================================

CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=DM+Serif+Display&display=swap');

:root {
    --cream: #FFF9E9;
    --paper: #FFFFFF;
    --ink: #252525;
    --muted: #77736B;
    --blue: #4285F4;
    --red: #EA4335;
    --yellow: #FABB05;
    --green: #34A853;
    --line: #E9E2D2;
}

.gradio-container {
    max-width: 1050px !important;
    margin: auto !important;
    background: var(--cream) !important;
    font-family: 'DM Sans', sans-serif !important;
}

body, .main {
    background: var(--cream) !important;
}

footer {
    display: none !important;
}

/* Top colour strip */
.top-strip {
    height: 7px;
    background: linear-gradient(
        90deg,
        var(--blue) 0 25%,
        var(--red) 25% 50%,
        var(--yellow) 50% 75%,
        var(--green) 75% 100%
    );
    border-radius: 10px;
    margin-bottom: 24px;
}

/* Header */
.brand-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 35px;
}

.brand {
    display: flex;
    align-items: center;
    gap: 10px;
    color: var(--ink);
    font-size: 19px;
    font-weight: 800;
}

.brand-icon {
    font-size: 29px;
    letter-spacing: -5px;
    font-weight: 900;
}

.brand-icon .b {color: var(--blue);}
.brand-icon .r {color: var(--red);}
.brand-icon .g {color: var(--green);}

.status-pill {
    background: #FFF0B9;
    color: #795900;
    padding: 9px 15px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 700;
}

/* Hero */
.hero {
    text-align: center;
    padding: 10px 10px 28px;
}

.hero-label {
    display: inline-block;
    background: var(--yellow);
    color: var(--ink);
    padding: 9px 20px;
    border-radius: 30px;
    font-size: 12px;
    font-weight: 800;
    transform: rotate(-2deg);
    box-shadow: 0 3px 0 #D9A500;
}

.hero h1 {
    font-family: 'DM Sans', sans-serif;
    font-size: clamp(38px, 7vw, 65px);
    font-weight: 900;
    line-height: 1.05;
    letter-spacing: -3px;
    margin: 25px 0 12px;
    color: var(--ink);
}

.hero h1 .blue {color: var(--blue);}
.hero h1 .red {color: var(--red);}
.hero h1 .yellow {color: #E7AA00;}
.hero h1 .green {color: var(--green);}

.hero p {
    color: var(--muted);
    font-family: 'DM Serif Display', serif;
    font-size: 17px;
    margin: 0;
}

/* Main card */
.chat-card {
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 25px;
    padding: 24px;
    box-shadow: 0 8px 25px rgba(65, 52, 25, 0.06);
    margin: 0 auto 25px;
}

.section-heading {
    color: var(--ink);
    font-size: 23px;
    font-weight: 800;
    margin-bottom: 5px;
}

.section-subtitle {
    font-family: 'DM Serif Display', serif;
    color: var(--muted);
    font-size: 15px;
    margin-bottom: 18px;
}

/* Chat window */
#chat-window {
    border: 1px solid var(--line) !important;
    border-radius: 18px !important;
    background: #FFFCF4 !important;
    padding: 12px !important;
}

.message {
    border-radius: 16px !important;
    font-size: 14px !important;
    line-height: 1.7 !important;
}

.user {
    background: #EAF2FF !important;
    border: 1px solid #D6E5FF !important;
}

.bot {
    background: #FFFFFF !important;
    border: 1px solid #ECE7DC !important;
}

/* Input */
#message-box textarea {
    background: #FFFFFF !important;
    border: 1px solid #DAD5C9 !important;
    border-radius: 14px !important;
    padding: 15px !important;
    font-size: 15px !important;
    box-shadow: none !important;
}

#message-box textarea:focus {
    border: 2px solid var(--blue) !important;
    box-shadow: none !important;
}

/* Buttons */
#send-btn {
    background: var(--blue) !important;
    color: white !important;
    border: none !important;
    border-radius: 13px !important;
    font-weight: 800 !important;
    min-height: 48px !important;
}

#send-btn:hover {
    background: #2869D8 !important;
}

#clear-btn {
    background: #F4F1E9 !important;
    color: var(--ink) !important;
    border: 1px solid var(--line) !important;
    border-radius: 13px !important;
    min-height: 48px !important;
}

/* Example prompts */
.prompt-btn {
    background: #F5F8FF !important;
    color: #2869B8 !important;
    border: 1px solid #D8E6FF !important;
    border-radius: 12px !important;
    font-size: 12px !important;
}

.prompt-btn:hover {
    background: #EAF2FF !important;
}

/* Information section */
.info-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin-top: 20px;
}

.info-item {
    background: #FFFCF4;
    border: 1px solid var(--line);
    border-radius: 15px;
    padding: 15px 10px;
    text-align: center;
}

.info-item strong {
    display: block;
    font-size: 13px;
    color: var(--ink);
    margin-bottom: 5px;
}

.info-item span {
    font-size: 11px;
    color: var(--muted);
}

.disclaimer {
    text-align: center;
    color: var(--muted);
    font-size: 12px;
    line-height: 1.7;
    padding: 15px 5px;
    font-family: 'DM Serif Display', serif;
}

@media (max-width: 600px) {
    .gradio-container {
        padding: 10px !important;
    }

    .chat-card {
        padding: 15px !important;
        border-radius: 20px !important;
    }

    .hero h1 {
        letter-spacing: -2px;
    }

    .brand {
        font-size: 16px;
    }

    .info-grid {
        grid-template-columns: 1fr;
    }
}
"""

theme = gr.themes.Base(
    primary_hue="blue",
    secondary_hue="yellow",
    neutral_hue="stone",
    font=["DM Sans", "sans-serif"],
    font_mono=["monospace"]
)

def respond(message, history):
    if not message.strip():
        yield history
        return

    updated = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": ""}
    ]

    for answer in chat(message, history):
        updated[-1]["content"] = answer
        yield updated


with gr.Blocks(theme=theme, css=CSS, title="Symptom Checker") as demo:

    gr.HTML("""
        <div class="top-strip"></div>

        <div class="brand-row">
            <div class="brand">
                <span class="brand-icon">
                    <span class="b">&lt;</span><span class="r">/</span><span class="g">&gt;</span>
                </span>
                Symptom Checker
            </div>
            <div class="status-pill">● STUDENT AI PROJECT</div>
        </div>

        <div class="hero">
            <div class="hero-label">YOUR HEALTH, UNDERSTOOD</div>
            <h1>
                <span class="blue">Symptom</span><br>
                <span class="red">Check</span><span class="yellow">er</span>
            </h1>
            <p>A simple way to explore what your symptoms might mean.</p>
        </div>
    """)

    with gr.Column(elem_classes=["chat-card"]):

        gr.HTML("""
            <div class="section-heading">Let's talk about how you feel.</div>
            <div class="section-subtitle">
                Describe your symptoms below. I'll help you explore possible conditions.
            </div>
        """)

        chatbot = gr.Chatbot(
            label="Conversation",
            type="messages",
            height=390,
            elem_id="chat-window",
            show_label=False,
            placeholder="""
            <div style="text-align:center; padding:25px;">
                <div style="font-size:38px;">🩺</div>
                <h3 style="color:#252525;">How are you feeling today?</h3>
                <p style="color:#77736B;">Start by telling me about your symptoms.</p>
            </div>
            """
        )

        with gr.Row():
            msg = gr.Textbox(
                placeholder="e.g. I have a fever and headache...",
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

        with gr.Row():
            clear = gr.Button("Clear conversation", elem_id="clear-btn")

        gr.HTML("""
            <div style="margin-top:22px; font-size:13px; font-weight:800; color:#252525;">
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

    gr.HTML("""
        <div class="info-grid">
            <div class="info-item">
                <strong>01 · Describe</strong>
                <span>Tell us how you feel.</span>
            </div>
            <div class="info-item">
                <strong>02 · Explore</strong>
                <span>See possible conditions.</span>
            </div>
            <div class="info-item">
                <strong>03 · Learn</strong>
                <span>Understand your symptoms.</span>
            </div>
        </div>

        <div class="disclaimer">
            Educational project only. Predictions are not medical diagnoses.
            Always consult a qualified healthcare professional for medical advice.
        </div>
    """)

    msg.submit(
        respond,
        inputs=[msg, chatbot],
        outputs=[chatbot]
    ).then(
        lambda: "",
        outputs=msg
    )

    send.click(
        respond,
        inputs=[msg, chatbot],
        outputs=[chatbot]
    ).then(
        lambda: "",
        outputs=msg
    )

    clear.click(
        lambda: ([], ""),
        outputs=[chatbot, msg]
    )


demo.queue().launch()

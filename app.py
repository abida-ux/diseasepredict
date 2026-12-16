
import json
import os
import re
import difflib
import time
from pathlib import Path

import joblib
import numpy as np
import gradio as gr
from merged_classifier import MergedBernoulliNB


# ==========================================
# 1. LOAD MODEL AND DATASETS
# ==========================================

BASE_DIR = Path(__file__).parent

model: MergedBernoulliNB = joblib.load(BASE_DIR / "model_merged.pkl")

with open(BASE_DIR / "symptoms_merged.json", "r", encoding="utf-8") as f:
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

    reply += "**Possible conditions (experimental model scores):**\n"

    for index in top_predictions:
        reply += (
            f"- {model.classes_[index]} "
            f"({probabilities[index] * 100:.0f}% model score)\n"
        )

    if len(found_symptoms) < 3:
        reply += "\nTell me more symptoms for a better prediction."

    reply += (
        "\n\n*Experimental scores are not calibrated medical probabilities "
        "or medical advice. "
        "See a doctor for any health concern.*"
    )

    return reply


# ==========================================
# 6. LOAD EXTERNAL CSS
# ==========================================

CSS_PATH = BASE_DIR / "style.css"

if not CSS_PATH.exists():
    raise FileNotFoundError(
        "style.css was not found. Make sure it is in the same folder as app.py."
    )

CSS = CSS_PATH.read_text(encoding="utf-8")


# ==========================================
# 7. GRADIO THEME
# ==========================================

theme = gr.themes.Soft(
    primary_hue="orange",
    secondary_hue="amber",
    neutral_hue="stone",
    font=["Plus Jakarta Sans", "sans-serif"],
    font_mono=["monospace"]
)


# ==========================================
# 8. CHAT RESPONSE HANDLER
# ==========================================

def respond(message, history):
    history = history or []

    if not message or not message.strip():
        yield gr.update(value=history), gr.update(), ""
        return

    message = message.strip()
    started_at = time.perf_counter()

    pending_history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": "Thinking"}
    ]

    yield (
        gr.update(value=pending_history, visible=True),
        gr.update(visible=False),
        ""
    )

    time.sleep(0.1)

    try:
        answer = build_reply(message, history)

    except Exception as e:
        print("CHAT ERROR:", repr(e))

        answer = (
            "Sorry, something went wrong while processing your message. "
            "Please try again."
        )

    remaining_animation_time = 0.7 - (time.perf_counter() - started_at)

    if remaining_animation_time > 0:
        time.sleep(remaining_animation_time)

    chunk_count = min(24, max(3, (len(answer) + 23) // 24))
    chunk_size = max(1, (len(answer) + chunk_count - 1) // chunk_count)

    for end in range(chunk_size, len(answer), chunk_size):
        partial_history = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": answer[:end]}
        ]
        yield (
            gr.update(value=partial_history, visible=True),
            gr.update(visible=False),
            ""
        )
        time.sleep(0.04)

    updated_history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer}
    ]

    yield (
        gr.update(value=updated_history, visible=True),
        gr.update(visible=False),
        ""
    )


# ==========================================
# 9. BUILD INTERFACE
# ==========================================

with gr.Blocks(
    title="Health Assistant",
    elem_id="app-shell",
    theme=theme,
    css=CSS
) as demo:

    with gr.Row(elem_id="app-layout", equal_height=True):

        # LEFT SIDEBAR
        with gr.Column(elem_id="sidebar", scale=0, min_width=260):

            gr.HTML("""
                <div class="sidebar-brand">
                    <div class="brand-mark">
                        <span>♥</span>
                        <i>⌁</i>
                    </div>
                    <div class="brand-copy">
                        <strong>Health Assistant</strong>
                        <small>Your AI Health Companion</small>
                    </div>
                </div>
            """)

            mobile_nav_close = gr.Button(
                "Close navigation",
                elem_id="mobile-nav-close"
            )

            new_chat = gr.Button(
                "＋  New Chat",
                elem_id="new-chat-btn"
            )

            gr.HTML('<div class="sidebar-section-label">RECENT CHATS</div>')

            gr.HTML("""
                <div class="history-placeholder">
                    <div class="history-icon">◷</div>
                    <div>
                        <strong>Your conversations</strong>
                        <small>Your recent chats will appear here.</small>
                    </div>
                </div>

                <div class="sidebar-divider"></div>

                <div class="sidebar-link">ⓘ &nbsp; About</div>
                <div class="sidebar-link">◇ &nbsp; Disclaimer</div>
            """)

            gr.HTML("""
                <div class="sidebar-bottom-card">
                    <div class="mini-heart">♥</div>
                    <div>
                        <strong>Your health matters</strong>
                        <small>Get informed. Stay healthy.</small>
                    </div>
                </div>
            """, elem_id="sidebar-bottom-wrap")

        # MAIN CHAT AREA
        with gr.Column(elem_id="main-panel", scale=1):

            with gr.Row(elem_id="topbar"):

                mobile_menu = gr.Checkbox(
                    label="Open navigation",
                    value=False,
                    interactive=True,
                    elem_id="mobile-nav-toggle"
                )

                gr.HTML("""
                    <div class="mobile-brand">
                        <span class="mobile-brand-mark">♥</span>
                        <strong>Health Assistant</strong>
                    </div>
                """)

                gr.HTML("""
                    <div class="online-pill">
                        <span></span> Online
                    </div>
                """)

            # WELCOME SCREEN
            welcome = gr.Column(elem_id="welcome-screen")

            with welcome:
                gr.HTML("""
                    <div class="welcome-content">

                        <div class="welcome-orb">
                            <div class="welcome-heart">
                                ♥<span>⌁</span>
                            </div>
                        </div>

                        <div class="welcome-title">
                            How can I help <em>you</em> today?
                        </div>

                        <p class="welcome-subtitle">
                            Describe your symptoms and let's understand them together.
                        </p>

                        <div class="suggestion-row">
                            <span class="suggestion-chip">♨ &nbsp; Fever</span>
                            <span class="suggestion-chip">⌕ &nbsp; Headache</span>
                            <span class="suggestion-chip">▣ &nbsp; Fatigue</span>
                            <span class="suggestion-chip">＋ &nbsp; Other symptoms</span>
                        </div>

                    </div>
                """)

            # CHATBOT OUTSIDE WELCOME SCREEN
            chatbot = gr.Chatbot(
                height=520,
                elem_id="chat-window",
                show_label=False,
                placeholder="Your conversation will appear here.",
                visible=False,
                type="messages"
            )

            # MESSAGE COMPOSER
            with gr.Column(elem_id="composer-area"):

                with gr.Row(elem_id="composer-row", equal_height=True):

                    msg = gr.Textbox(
                        placeholder="Describe your symptoms...",
                        show_label=False,
                        lines=1,
                        max_lines=4,
                        scale=8,
                        elem_id="message-box",
                        container=False
                    )

                    send = gr.Button(
                        "↑",
                        elem_id="send-btn",
                        scale=0,
                        min_width=58
                    )

                gr.HTML("""
                    <div class="medical-note">
                        ⓘ &nbsp; AI predictions are not a substitute for professional medical advice.
                    </div>
                """)

    # ==========================================
    # EVENT HANDLERS
    # ==========================================

    msg.submit(
        fn=respond,
        inputs=[msg, chatbot],
        outputs=[chatbot, welcome, msg]
    )

    send.click(
        fn=respond,
        inputs=[msg, chatbot],
        outputs=[chatbot, welcome, msg]
    )

    # NEW CHAT
    new_chat.click(
        fn=lambda: (
            gr.update(value=[], visible=False),
            gr.update(visible=True),
            "",
            False
        ),
        inputs=[],
        outputs=[chatbot, welcome, msg, mobile_menu]
    )

    mobile_nav_close.click(
        fn=lambda: False,
        inputs=[],
        outputs=[mobile_menu]
    )


# ==========================================
# 10. LAUNCH
# ==========================================

demo.queue().launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", "7860")),
)

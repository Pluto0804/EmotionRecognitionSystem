from __future__ import annotations

import html
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import requests
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
CLOSEAI_BASE_URL = "https://api.openai-proxy.org/v1"
CLOSEAI_MODEL = "gpt-4o-mini"
MODEL_DIR = Path(
    os.getenv("GOEMOTIONS_MODEL_DIR", str(PROJECT_ROOT / "models" / "best_model"))
)

DEFAULT_EXAMPLES = [
    {
        "name": "短句 / 日常聊天",
        "text": (
            "lol that honestly made my whole morning, thank you! I was sleepy and kind of annoyed "
            "when I opened my phone, but your message was so unexpectedly sweet that I actually "
            "laughed out loud. I am still smiling while typing this."
        ),
    },
    {
        "name": "中句 / 情绪混合",
        "text": (
            "I am proud of what we finished, because the project finally feels real after so many "
            "messy drafts and late-night fixes. At the same time, I am still nervous about tomorrow's "
            "presentation, especially the part where people might ask questions we did not prepare for. "
            "I want to believe it will go well, but my brain keeps replaying every possible mistake."
        ),
    },
    {
        "name": "长句 / 学术表达",
        "text": (
            "Although the proposed method improves interpretability in several qualitative cases, "
            "the evidence remains incomplete, and I am uncertain whether the observed gains will "
            "generalize to noisier real-world samples. The experimental results are encouraging in "
            "controlled settings, yet the error analysis suggests that minority categories remain "
            "fragile and context-dependent. This makes the conclusion promising but not entirely "
            "settled, so I would describe the contribution as useful, cautious, and still open to "
            "further validation."
        ),
    },
]

LABEL_META = {
    "admiration": ("钦佩", "🌟", "#F2C879", "warm"),
    "amusement": ("愉悦", "😄", "#E8B86D", "warm"),
    "anger": ("愤怒", "😠", "#36527C", "cool"),
    "annoyance": ("烦躁", "😒", "#496A92", "cool"),
    "approval": ("认可", "👍", "#DDB96F", "warm"),
    "caring": ("关心", "🤲", "#CFA7C8", "warm"),
    "confusion": ("困惑", "😵", "#7B88B8", "mind"),
    "curiosity": ("好奇", "🔎", "#6FA7C4", "mind"),
    "desire": ("渴望", "✨", "#D6A06D", "warm"),
    "disappointment": ("失望", "😞", "#314A73", "cool"),
    "disapproval": ("不赞同", "🙅", "#3E5D88", "cool"),
    "disgust": ("厌恶", "🤢", "#477083", "cool"),
    "embarrassment": ("尴尬", "😳", "#5A7C91", "cool"),
    "excitement": ("兴奋", "⚡", "#D99A7B", "warm"),
    "fear": ("恐惧", "😨", "#2F436D", "cool"),
    "gratitude": ("感激", "🙏", "#D08A5B", "warm"),
    "grief": ("悲痛", "💧", "#2C3E66", "cool"),
    "joy": ("快乐", "😊", "#E6BF61", "warm"),
    "love": ("喜爱", "💗", "#D889A5", "warm"),
    "nervousness": ("紧张", "🫣", "#43617F", "cool"),
    "optimism": ("乐观", "🌤️", "#DFA35F", "warm"),
    "pride": ("自豪", "🏆", "#C98EBE", "warm"),
    "realization": ("意识到", "💡", "#8193C5", "mind"),
    "relief": ("宽慰", "🌿", "#BFC87A", "warm"),
    "remorse": ("懊悔", "😔", "#344B68", "cool"),
    "sadness": ("悲伤", "🌧️", "#2E5278", "cool"),
    "surprise": ("惊讶", "😮", "#866FAE", "mind"),
    "neutral": ("中性", "⚖", "#8E98A5", "neutral"),
}

POSITIVE = {
    "admiration",
    "amusement",
    "approval",
    "caring",
    "desire",
    "excitement",
    "gratitude",
    "joy",
    "love",
    "optimism",
    "pride",
    "relief",
}
NEGATIVE = {
    "anger",
    "annoyance",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "fear",
    "grief",
    "nervousness",
    "remorse",
    "sadness",
}
COGNITIVE = {"confusion", "curiosity", "realization", "surprise"}

def meta(label: str) -> tuple[str, str, str, str]:
    return LABEL_META.get(label, (label, "•", "#8EA4C8", "neutral"))


def page_style() -> None:
    st.markdown(
        """
        <style>
        html, body, [data-testid="stAppViewContainer"] {
            background:
              radial-gradient(circle at top left, rgba(83, 110, 164, .22), transparent 34rem),
              radial-gradient(circle at 82% 16%, rgba(37, 58, 95, .34), transparent 36rem),
              #070a12;
            color: #eef4fb;
        }
        [data-testid="stSidebar"] {
            background: #101522;
            border-right: 1px solid rgba(255,255,255,.08);
        }
        [data-testid="stHeader"] {
            background: rgba(7, 10, 18, .72);
        }
        .block-container {
            max-width: 1180px;
            padding-top: 1.1rem;
            padding-bottom: 2.4rem;
        }
        h1, h2, h3, h4, h5, h6,
        [data-testid="stMarkdownContainer"] h1,
        [data-testid="stMarkdownContainer"] h2,
        [data-testid="stMarkdownContainer"] h3,
        [data-testid="stMarkdownContainer"] h4 {
            color: #f6f9fd !important;
            letter-spacing: 0;
        }
        [data-testid="stMarkdownContainer"] a[href^="#"] {
            display: none !important;
        }
        [data-testid="stMetricLabel"],
        [data-testid="stMetricLabel"] p,
        [data-testid="stMetricLabel"] div {
            color: #ffffff !important;
        }
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p,
        .stCaptionContainer,
        .stCaptionContainer p {
            color: #f2f6fb !important;
        }
        p, label, span {
            letter-spacing: 0;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3 {
            color: #f6f9fd !important;
        }
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] label p,
        [data-testid="stSidebar"] .stSlider label,
        [data-testid="stSidebar"] .stSlider label p {
            color: #ffffff !important;
            font-weight: 650 !important;
        }
        .stButton > button {
            background: #172136 !important;
            color: #f5f8fc !important;
            border: 1px solid rgba(255,255,255,.16) !important;
            border-radius: 8px !important;
            box-shadow: none !important;
        }
        .stButton > button:hover {
            background: #20304f !important;
            border-color: rgba(255,255,255,.28) !important;
            color: #ffffff !important;
        }
        .stButton > button[kind="primary"],
        .stButton > button[data-testid="baseButton-primary"],
        button[data-testid="baseButton-primary"] {
            background: #243A63 !important;
            color: #ffffff !important;
            border-color: #45699f !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stButton > button[kind="primary"]:focus,
        .stButton > button[kind="primary"]:active,
        .stButton > button[data-testid="baseButton-primary"]:hover,
        .stButton > button[data-testid="baseButton-primary"]:focus,
        .stButton > button[data-testid="baseButton-primary"]:active,
        button[data-testid="baseButton-primary"]:hover,
        button[data-testid="baseButton-primary"]:focus,
        button[data-testid="baseButton-primary"]:active {
            background: #2A4675 !important;
            color: #ffffff !important;
            border-color: #89A4CF !important;
            box-shadow: 0 0 0 2px rgba(42,70,117,.32) !important;
        }
        div[data-baseweb="slider"] div[role="slider"] {
            background-color: #2A4675 !important;
            border-color: #89A4CF !important;
            box-shadow: 0 0 0 2px rgba(42,70,117,.35) !important;
        }
        div[data-baseweb="slider"] div[role="slider"]::before,
        div[data-baseweb="slider"] div[role="slider"]::after {
            background-color: #2A4675 !important;
            border-color: #89A4CF !important;
        }
        div[data-baseweb="slider"] [data-testid="stThumbValue"],
        div[data-baseweb="slider"] [class*="ThumbValue"],
        div[data-baseweb="slider"] [class*="thumbValue"] {
            color: #DDE8F8 !important;
            background: transparent !important;
            border-color: transparent !important;
            box-shadow: none !important;
        }
        .stSlider [data-testid="stTickBar"],
        .stSlider [data-testid="stTickBar"] div,
        .stSlider [data-testid="stTickBar"] span,
        .stSlider [data-testid="stTickBarMin"],
        .stSlider [data-testid="stTickBarMax"] {
            color: #DDE8F8 !important;
            background: transparent !important;
            box-shadow: none !important;
        }
        button[data-baseweb="tab"] {
            color: #DDE8F8 !important;
        }
        button[data-baseweb="tab"] p {
            color: #DDE8F8 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] p {
            color: #B9CDF6 !important;
            font-weight: 760 !important;
        }
        button[data-baseweb="tab"]:hover p {
            color: #FFFFFF !important;
        }
        div[data-baseweb="tab-highlight"] {
            background-color: #2A4675 !important;
        }
        div[data-baseweb="tab-border"] {
            background-color: rgba(185,205,246,.16) !important;
        }
        .hero {
            padding: 1.3rem 0 1rem 0;
            border-bottom: 1px solid rgba(255,255,255,.14);
            margin-bottom: 1.1rem;
        }
        .hero-title {
            font-size: 2.25rem;
            font-weight: 780;
            line-height: 1.18;
            margin: 0;
            color: #ffffff;
        }
        .hero-subtitle {
            color: #b7c3d0;
            font-size: 1.03rem;
            margin-top: .48rem;
            max-width: 790px;
        }
        .result-strip {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: .85rem;
            margin: 1.1rem 0 .9rem 0;
        }
        .metric-card, .soft-panel, .chat-card, .bubble-board {
            border: 1px solid rgba(255,255,255,.12);
            border-radius: 10px;
            background: rgba(18, 24, 39, .82);
            box-shadow: 0 16px 34px rgba(0,0,0,.24);
        }
        .metric-card {
            padding: .95rem 1rem;
        }
        .metric-label {
            color: #9eb0c2;
            font-size: .82rem;
            margin-bottom: .38rem;
        }
        .metric-value {
            color: #fff;
            font-size: 1.18rem;
            font-weight: 720;
            overflow-wrap: anywhere;
        }
        .soft-panel {
            padding: 1rem;
            color: #dce7f0;
        }
        .chat-card {
            padding: 1.05rem;
            min-height: 240px;
        }
        .chat-name {
            color: #b9cdf6;
            font-weight: 780;
            margin-bottom: .65rem;
            font-size: 1.03rem;
        }
        .chat-bubble {
            background: linear-gradient(135deg, rgba(36,58,99,.62), rgba(24,32,52,.86));
            border: 1px solid rgba(185,205,246,.2);
            border-radius: 14px 14px 14px 4px;
            color: #f5f8fb;
            padding: .85rem .9rem;
            line-height: 1.64;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: .48rem;
            margin: .45rem 0 1rem 0;
        }
        .pill {
            display: inline-flex;
            align-items: center;
            gap: .35rem;
            border: 1px solid rgba(255,255,255,.14);
            border-radius: 999px;
            padding: .38rem .68rem;
            background: rgba(255,255,255,.07);
            color: #f3f7fb;
            font-size: .9rem;
        }
        .small-note {
            color: #aab8c8;
            font-size: .9rem;
            line-height: 1.55;
        }
        .stTextArea textarea {
            background: rgba(18,24,39,.9);
            color: #f5f8fb;
            border-color: rgba(255,255,255,.16);
        }
        .bubble-board {
            position: relative;
            height: 360px;
            overflow: hidden;
            padding: 12px;
            background:
              linear-gradient(180deg, rgba(255,255,255,.04), rgba(255,255,255,.01)),
              rgba(16, 21, 34, .9);
        }
        .emotion-bubble {
            position: absolute;
            border-radius: 24px;
            border: 1px solid rgba(255,255,255,.42);
            box-shadow: inset 0 1px 0 rgba(255,255,255,.18), 0 14px 28px rgba(0,0,0,.22);
            color: #07101d;
            padding: .65rem .75rem;
            overflow: hidden;
            transition: left .35s ease, top .35s ease, width .35s ease, height .35s ease;
            animation-name: bubbleBreathe;
            animation-timing-function: ease-in-out;
            animation-iteration-count: infinite;
            animation-direction: alternate;
            will-change: transform;
        }
        @keyframes bubbleBreathe {
            0% { transform: translate3d(-1px, 1px, 0) scale(1); }
            100% { transform: translate3d(1px, -1px, 0) scale(1.004); }
        }
        .bubble-face {
            position: absolute;
            top: 12%;
            right: 14%;
            font-size: clamp(1.15rem, 2.6vw, 1.8rem);
        }
        .bubble-label {
            position: absolute;
            left: 16%;
            bottom: 25%;
            font-weight: 860;
            font-size: clamp(1rem, 2.5vw, 2rem);
            line-height: 1.05;
        }
        .bubble-score {
            position: absolute;
            right: 15%;
            bottom: 13%;
            font-weight: 760;
            font-size: clamp(.82rem, 1.8vw, 1.2rem);
        }
        .bubble-en {
            position: absolute;
            left: 16%;
            top: 13%;
            font-size: .76rem;
            opacity: .74;
            font-weight: 700;
        }
        @media (max-width: 760px) {
            .result-strip { grid-template-columns: 1fr; }
            .hero-title { font-size: 1.62rem; }
            .bubble-board {
                height: 430px;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_model(model_dir: str):
    model_path = Path(model_dir)
    if not model_path.exists():
        raise FileNotFoundError(f"Model directory not found: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    labels = json.loads((model_path / "label_names.json").read_text(encoding="utf-8"))
    threshold_path = model_path / "best_threshold.txt"
    threshold = float(threshold_path.read_text(encoding="utf-8").strip()) if threshold_path.exists() else 0.35
    return tokenizer, model, labels, threshold, str(device)


@st.cache_data(show_spinner=False)
def load_chat_api_key() -> str | None:
    env_key = os.getenv("CLOSEAI_API_KEY")
    if env_key:
        return env_key.strip()
    return None


def chat_completions_url() -> str:
    base = os.getenv("CLOSEAI_BASE_URL", CLOSEAI_BASE_URL)
    base = base.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def predict(text: str, top_k: int, threshold: float):
    tokenizer, model, labels, _, device_name = load_model(str(MODEL_DIR))
    device = torch.device(device_name)
    encoded = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt",
    )
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        logits = model(**encoded).logits
        scores = torch.sigmoid(logits).cpu().numpy()[0]

    top_items, display_items = build_items_from_scores(scores, labels, top_k, threshold)
    return top_items, display_items, scores, labels


def build_items_from_scores(scores: np.ndarray, labels: list[str], top_k: int, threshold: float) -> tuple[list[dict], list[dict]]:
    order = np.argsort(scores)[::-1]
    top_items = []
    for i in order[:top_k]:
        zh, icon, color, group = meta(labels[i])
        top_items.append(
            {
                "label": labels[i],
                "label_zh": zh,
                "emoji": icon,
                "color": color,
                "group": group,
                "score": float(scores[i]),
            }
        )
    display_items = [item for item in top_items if item["score"] >= threshold]
    if not display_items:
        display_items = [top_items[0]]
    return top_items, display_items


def describe_tone(top_items: list[dict]) -> tuple[str, str]:
    top_label = top_items[0]["label"]
    pos_score = sum(item["score"] for item in top_items if item["label"] in POSITIVE)
    neg_score = sum(item["score"] for item in top_items if item["label"] in NEGATIVE)
    cog_score = sum(item["score"] for item in top_items if item["label"] in COGNITIVE)

    if top_label == "neutral":
        return "整体偏中性", "文本没有明显强烈情绪，可能更接近陈述、说明或平静表达。"
    if pos_score > neg_score * 1.25:
        return "整体偏积极", "积极、认可、感谢或愉悦相关信号更明显。"
    if neg_score > pos_score * 1.25:
        return "整体偏消极", "失望、烦躁、担忧或悲伤相关信号更明显。"
    if cog_score > max(pos_score, neg_score) * 0.8:
        return "带有探索感", "文本可能包含好奇、困惑、意识到或惊讶等认知型情绪。"
    return "情绪较混合", "文本可能同时表达多种情绪，适合结合 Top-k 结果一起理解。"


def confidence_text(score: float) -> str:
    if score >= 0.7:
        return "很明显"
    if score >= 0.45:
        return "比较明显"
    if score >= 0.25:
        return "有一定迹象"
    return "较弱"


def build_chat_prompt(text: str, top_items: list[dict], display_items: list[dict]) -> list[dict]:
    emotion_lines = "\n".join(
        f"- {item['label']} ({item['label_zh']}): {item['score']:.3f}"
        for item in top_items[:6]
    )
    threshold_line = ", ".join(item["label"] for item in display_items)
    return [
        {
            "role": "system",
            "content": (
                "You are Mood Mate, a warm and casual emotional response companion inside an emotion "
                "recognition demo. Reply in Chinese. Do not mention that you are an AI model. "
                "Use a conversational tone, not a clinical report. Keep it to 2-3 short sentences. "
                "Respond to the user's likely feeling based on the model's emotion labels. "
                "Do not overclaim, diagnose, or give medical advice. "
                "Important: never imply that you caused the user's emotion or that the user's thanks "
                "is directed at you. If the text thanks or praises someone/something, refer to it as "
                "'那个人', '这件事', or '这份经历' instead of '我'."
            ),
        },
        {
            "role": "user",
            "content": (
                f"User text:\n{text}\n\n"
                f"Top emotion scores:\n{emotion_lines}\n\n"
                f"Labels above threshold: {threshold_line}\n\n"
                "Please write a short, friendly response to the user."
            ),
        },
    ]


def generate_chat_reply(text: str, top_items: list[dict], display_items: list[dict]) -> str:
    api_key = load_chat_api_key()
    if not api_key:
        return "Mood Mate 暂时没有读到 API key。把 key 表格放在 showcase 目录后，我就能根据识别结果实时回复。"

    payload = {
        "model": os.getenv("CLOSEAI_MODEL", CLOSEAI_MODEL),
        "messages": build_chat_prompt(text, top_items, display_items),
        "temperature": 0.75,
        "max_tokens": 150,
    }
    try:
        response = requests.post(
            chat_completions_url(),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json=payload,
            timeout=18,
        )
        response.raise_for_status()
        data = response.json()
        return polish_chat_reply(data["choices"][0]["message"]["content"].strip())
    except Exception as exc:
        return f"Mood Mate 这会儿没连上 API，但情绪识别已经完成了。可以稍后再试，或检查 CLOSEAI_BASE_URL 设置。错误：{type(exc).__name__}"


def polish_chat_reply(reply: str) -> str:
    replacements = {
        "我很开心": "听起来这份感受很开心",
        "很高兴能让你的一天变得更美好": "很高兴这件事让你的一天变得更美好",
        "能让你的一天变得更美好": "这件事让你的一天变得更美好",
        "让我能让你的": "让这件事让你的",
        "我能让你": "这件事能让你",
        "我让你": "这件事让你",
    }
    cleaned = reply
    for old, new in replacements.items():
        cleaned = cleaned.replace(old, new)
    return cleaned


def normalize_areas(items: list[dict], width: float, height: float) -> list[float]:
    weights = [max(item["score"], 0.015) ** 0.72 for item in items]
    total = sum(weights) or 1.0
    scale = width * height / total
    return [weight * scale for weight in weights]


def mosaic_template(count: int) -> list[dict] | None:
    templates = {
        1: [
            {"x": 0, "y": 0, "w": 100, "h": 100},
        ],
        2: [
            {"x": 0, "y": 0, "w": 58, "h": 100},
            {"x": 58, "y": 0, "w": 42, "h": 100},
        ],
        3: [
            {"x": 0, "y": 0, "w": 58, "h": 100},
            {"x": 58, "y": 0, "w": 42, "h": 52},
            {"x": 58, "y": 52, "w": 42, "h": 48},
        ],
        4: [
            {"x": 0, "y": 0, "w": 55, "h": 58},
            {"x": 55, "y": 0, "w": 45, "h": 58},
            {"x": 0, "y": 58, "w": 38, "h": 42},
            {"x": 38, "y": 58, "w": 62, "h": 42},
        ],
        5: [
            {"x": 0, "y": 0, "w": 48, "h": 62},
            {"x": 48, "y": 0, "w": 33, "h": 62},
            {"x": 81, "y": 0, "w": 19, "h": 62},
            {"x": 0, "y": 62, "w": 57, "h": 38},
            {"x": 57, "y": 62, "w": 43, "h": 38},
        ],
        6: [
            {"x": 0, "y": 0, "w": 46, "h": 60},
            {"x": 46, "y": 0, "w": 34, "h": 60},
            {"x": 80, "y": 0, "w": 20, "h": 60},
            {"x": 0, "y": 60, "w": 32, "h": 40},
            {"x": 32, "y": 60, "w": 38, "h": 40},
            {"x": 70, "y": 60, "w": 30, "h": 40},
        ],
        7: [
            {"x": 0, "y": 0, "w": 42, "h": 60},
            {"x": 42, "y": 0, "w": 31, "h": 60},
            {"x": 73, "y": 0, "w": 27, "h": 34},
            {"x": 73, "y": 34, "w": 27, "h": 26},
            {"x": 0, "y": 60, "w": 29, "h": 40},
            {"x": 29, "y": 60, "w": 38, "h": 40},
            {"x": 67, "y": 60, "w": 33, "h": 40},
        ],
        8: [
            {"x": 0, "y": 0, "w": 40, "h": 58},
            {"x": 40, "y": 0, "w": 30, "h": 58},
            {"x": 70, "y": 0, "w": 30, "h": 31},
            {"x": 70, "y": 31, "w": 30, "h": 27},
            {"x": 0, "y": 58, "w": 24, "h": 42},
            {"x": 24, "y": 58, "w": 30, "h": 42},
            {"x": 54, "y": 58, "w": 23, "h": 42},
            {"x": 77, "y": 58, "w": 23, "h": 42},
        ],
        9: [
            {"x": 0, "y": 0, "w": 38, "h": 57},
            {"x": 38, "y": 0, "w": 29, "h": 57},
            {"x": 67, "y": 0, "w": 20, "h": 35},
            {"x": 87, "y": 0, "w": 13, "h": 35},
            {"x": 67, "y": 35, "w": 33, "h": 22},
            {"x": 0, "y": 57, "w": 24, "h": 43},
            {"x": 24, "y": 57, "w": 31, "h": 43},
            {"x": 55, "y": 57, "w": 22, "h": 43},
            {"x": 77, "y": 57, "w": 23, "h": 43},
        ],
        10: [
            {"x": 0, "y": 0, "w": 36, "h": 56},
            {"x": 36, "y": 0, "w": 28, "h": 56},
            {"x": 64, "y": 0, "w": 22, "h": 34},
            {"x": 86, "y": 0, "w": 14, "h": 34},
            {"x": 64, "y": 34, "w": 36, "h": 22},
            {"x": 0, "y": 56, "w": 22, "h": 44},
            {"x": 22, "y": 56, "w": 28, "h": 44},
            {"x": 50, "y": 56, "w": 20, "h": 44},
            {"x": 70, "y": 56, "w": 17, "h": 44},
            {"x": 87, "y": 56, "w": 13, "h": 44},
        ],
    }
    return templates.get(count)


def worst_ratio(row: list[float], side: float) -> float:
    if not row:
        return float("inf")
    row_sum = sum(row)
    row_min = min(row)
    row_max = max(row)
    side_sq = side * side
    return max(side_sq * row_max / (row_sum * row_sum), (row_sum * row_sum) / (side_sq * row_min))


def layout_row(row: list[float], x: float, y: float, width: float, height: float) -> tuple[list[dict], float, float, float, float]:
    rects = []
    row_sum = sum(row)
    if width >= height:
        row_height = row_sum / width
        cursor_x = x
        for area in row:
            rect_width = area / row_height
            rects.append({"x": cursor_x, "y": y, "w": rect_width, "h": row_height})
            cursor_x += rect_width
        return rects, x, y + row_height, width, height - row_height

    row_width = row_sum / height
    cursor_y = y
    for area in row:
        rect_height = area / row_width
        rects.append({"x": x, "y": cursor_y, "w": row_width, "h": rect_height})
        cursor_y += rect_height
    return rects, x + row_width, y, width - row_width, height


def treemap_rects(items: list[dict], width: float = 100.0, height: float = 100.0) -> list[dict]:
    template = mosaic_template(len(items))
    if template is not None:
        return template

    areas = normalize_areas(items, width, height)
    rects = []
    row: list[float] = []
    remaining = list(areas)
    x = y = 0.0
    w = width
    h = height

    while remaining:
        area = remaining[0]
        side = min(w, h)
        if not row or worst_ratio(row + [area], side) <= worst_ratio(row, side):
            row.append(area)
            remaining.pop(0)
        else:
            new_rects, x, y, w, h = layout_row(row, x, y, w, h)
            rects.extend(new_rects)
            row = []
    if row:
        new_rects, x, y, w, h = layout_row(row, x, y, w, h)
        rects.extend(new_rects)
    return rects


def make_bubble_board(items: list[dict]) -> str:
    cards = []
    rects = treemap_rects(items)
    gap = 0.9
    for index, (item, rect) in enumerate(zip(items, rects)):
        score_text = f"{item['score'] * 100:.0f}"
        left = rect["x"] + gap / 2
        top = rect["y"] + gap / 2
        width = max(rect["w"] - gap, 5.0)
        height = max(rect["h"] - gap, 8.0)
        delay = -(index * 0.45)
        duration = 4.8 + (index % 3) * 0.8
        cards.append(
            f'<div class="emotion-bubble" style="left:{left}%; top:{top}%; '
            f'width:{width}%; height:{height}%; background:{item["color"]}; '
            f'animation-duration:{duration}s; animation-delay:{delay}s;">'
            f'<div class="bubble-en">{html.escape(item["label"])}</div>'
            f'<div class="bubble-face">{html.escape(item["emoji"])}</div>'
            f'<div class="bubble-label">{html.escape(item["label_zh"])}</div>'
            f'<div class="bubble-score">{score_text}</div>'
            f'</div>'
        )
    return f'<div class="bubble-board">{"".join(cards)}</div>'


def add_history(text: str, top_items: list[dict], display_items: list[dict]) -> None:
    st.session_state.setdefault("history", [])
    st.session_state.history.insert(
        0,
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "text": text,
            "top": top_items[0],
            "display_labels": [item["label"] for item in display_items],
        },
    )
    st.session_state.history = st.session_state.history[:8]


def render_summary(top_items: list[dict], display_items: list[dict], threshold: float) -> None:
    tone, explanation = describe_tone(top_items)
    top = top_items[0]

    st.markdown(
        f"""
        <div class="result-strip">
            <div class="metric-card">
                <div class="metric-label">主要情绪</div>
                <div class="metric-value">{top["emoji"]} {top["label_zh"]} / {top["label"]}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">强度判断</div>
                <div class="metric-value">{confidence_text(top["score"])}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">整体倾向</div>
                <div class="metric-value">{tone}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(f'<div class="soft-panel">{explanation}</div>', unsafe_allow_html=True)

    display_labels = {item["label"] for item in display_items}
    st.markdown("#### 识别到的情绪")
    pill_html = ""
    for item in display_items:
        pill_html += (
            f'<span class="pill" style="border-color:{item["color"]};">'
            f'{item["emoji"]} {item["label_zh"]} '
            f'<span class="small-note">{item["label"]} {item["score"]:.2f}</span></span>'
        )
    st.markdown(f'<div class="pill-row">{pill_html}</div>', unsafe_allow_html=True)
    st.caption(f"当前只展示分数 >= {threshold:.2f} 的情绪；如果没有标签超过阈值，则展示最高分情绪。拖动阈值或最多展示数会自动更新泡泡面积与布局。")

    st.markdown("#### 情绪泡泡")
    st.markdown(make_bubble_board(display_items), unsafe_allow_html=True)

    with st.expander("查看 Top-k 详细分数"):
        rows = [
            {
                "情绪": f"{item['emoji']} {item['label_zh']}",
                "英文标签": item["label"],
                "分数": round(item["score"], 4),
                "是否展示": "是" if item["label"] in display_labels else "低于阈值",
            }
            for item in top_items
        ]
        st.dataframe(rows, hide_index=True, use_container_width=True)


def render_sidebar(default_threshold: float) -> tuple[int, float]:
    with st.sidebar:
        st.markdown("### 设置")
        top_k = st.slider("最多展示情绪数", 3, 10, 6)
        default_threshold = 0.05
        threshold = st.slider("多标签识别阈值", 0.01, 0.50, default_threshold, 0.01)

        st.markdown("### 示例文本")
        for example in DEFAULT_EXAMPLES:
            if st.button(example["name"], use_container_width=True):
                st.session_state.input_text = example["text"]

        st.markdown("### 最近记录")
        history = st.session_state.get("history", [])
        if not history:
            st.caption("还没有分析记录。")
        for item in history[:5]:
            st.markdown(
                f"**{item['time']}**  {item['top']['emoji']} {item['top']['label_zh']}  "
                f"`{item['top']['score']:.2f}`"
            )
            st.caption(item["text"][:58] + ("..." if len(item["text"]) > 58 else ""))
    return top_k, threshold


def render_chatbot(reply: str | None) -> None:
    message = reply or "Drop a sentence on the left."
    st.markdown(
        f"""
        <div class="chat-card">
            <div class="chat-name">Mood Mate</div>
            <div class="chat-bubble">{html.escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_analyzer(top_k: int, threshold: float) -> None:
    left, right = st.columns([1.08, 0.92], gap="large")
    with left:
        st.markdown("### 输入文本")
        text = st.text_area(
            "输入一段英文评论或句子",
            key="input_text",
            height=175,
            placeholder="例如：I am nervous about tomorrow, but also excited to try.",
            label_visibility="collapsed",
        )
        analyze = st.button("开始识别", type="primary", use_container_width=True)

    if analyze:
        if not text.strip():
            st.warning("请先输入一段英文文本。")
        else:
            with st.spinner("正在识别文本里的情绪信号..."):
                top_items, display_items, scores, labels = predict(text.strip(), top_k=top_k, threshold=threshold)
            add_history(text.strip(), top_items, display_items)
            reply = generate_chat_reply(text.strip(), top_items, display_items)
            st.session_state.last_result = {
                "top_items": top_items,
                "display_items": display_items,
                "text": text.strip(),
                "reply": reply,
                "scores": scores.tolist(),
                "labels": labels,
            }

    result = st.session_state.get("last_result")
    if result and "scores" in result and "labels" in result:
        scores = np.array(result["scores"], dtype=float)
        top_items, display_items = build_items_from_scores(scores, result["labels"], top_k, threshold)
        result["top_items"] = top_items
        result["display_items"] = display_items
        st.session_state.last_result = result

    with right:
        render_chatbot(result["reply"] if result else None)

    if result:
        render_summary(result["top_items"], result["display_items"], threshold)


def render_about() -> None:
    st.markdown("### 项目说明")
    st.markdown(
        """
        <div class="soft-panel small-note">
        本系统基于 GoEmotions 数据集，目标是识别英文文本中的细粒度情绪。
        与普通正面/负面/中性分类不同，这里使用的是多标签情绪识别：
        一句话可以同时带有多个情绪，例如“失望但仍然乐观”。
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("情绪标签", "28 类")
    c2.metric("模型", "RoBERTa-base")
    c3.metric("输入语言", "英文文本")

    st.markdown("### 模型怎么工作")
    st.markdown(
        """
        1. 用户输入英文文本。
        2. 系统把文本切分成模型能理解的 token。
        3. RoBERTa 模型为 28 个情绪标签分别输出一个分数。
        4. 前端先取 Top-k 候选，再只展示分数超过阈值的情绪。
        5. Mood Mate 调用 API，根据识别出的情绪生成一句自然的回应。
        """
    )

    st.markdown("### 28 个情绪标签")
    label_html = ""
    for en, (zh, icon, color, _) in LABEL_META.items():
        label_html += (
            f'<span class="pill" style="border-color:{color};">'
            f'{icon} {zh} <span class="small-note">{en}</span></span>'
        )
    st.markdown(f'<div class="pill-row">{label_html}</div>', unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="GoEmotions 情绪识别系统",
        page_icon="✨",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    page_style()

    st.markdown(
        """
        <div class="hero">
            <p class="hero-title">GoEmotions 情绪识别系统</p>
            <p class="hero-subtitle">
            输入一段英文文本，系统会识别其中可能包含的细粒度情绪，并用直观结果帮助用户理解语气和情绪倾向。
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        _, _, _, default_threshold, _ = load_model(str(MODEL_DIR))
    except Exception as exc:
        st.error("模型加载失败，请确认 member3 的 best_model 文件夹存在且依赖已安装。")
        st.code(str(exc))
        return

    top_k, threshold = render_sidebar(default_threshold)
    tab_analyze, tab_about = st.tabs(["情绪识别", "项目说明"])

    with tab_analyze:
        render_analyzer(top_k, threshold)
    with tab_about:
        render_about()


if __name__ == "__main__":
    main()

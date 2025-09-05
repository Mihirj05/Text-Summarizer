"""
Universal Text Summarizer – Streamlit
-------------------------------------
Features:
- Summarize raw text or a web page URL
- Auto language detection (langdetect)
- Frequency-based extractive summarization (NLTK)
- Optional translation to English (deep-translator -> googletrans -> graceful fallback)
- Download summary as .txt
"""

import re
import heapq
import urllib.request
from html import unescape
from typing import Dict, List, Tuple
from io import StringIO

import streamlit as st
from bs4 import BeautifulSoup

# --- NLTK setup (offline tokenizers/stopwords) ---
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize

# --- Language detection ---
from langdetect import detect

# ---------------------- UI CONFIG ----------------------
st.set_page_config(
    page_title="Universal Text Summarizer",
    page_icon="📚",
    layout="wide"
)

# ---------------------- CACHED SETUP ----------------------
@st.cache_resource
def setup_nltk() -> None:
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)

setup_nltk()

@st.cache_resource
def get_translator_backend():
    """
    Returns (backend_name, translate_fn or None)
    translate_fn(text: str, src_lang: str) -> str
    """
    # Prefer deep-translator (usually more reliable)
    try:
        from deep_translator import GoogleTranslator as DTGoogle
        def _translate_fn(text: str, src: str) -> str:
            # Auto-detect to reduce lang-code mismatches
            return DTGoogle(source="auto", target="en").translate(text)
        return "deep-translator", _translate_fn
    except Exception:
        pass

    # Fallback: googletrans
    try:
        from googletrans import Translator  # type: ignore
        _gt = Translator()
        def _translate_fn(text: str, src: str) -> str:
            return _gt.translate(text, src=src, dest="en").text
        return "googletrans", _translate_fn
    except Exception:
        return None, None

TRANSLATOR_BACKEND, TRANSLATE_FN = get_translator_backend()

# ---------------------- MAPPINGS ----------------------
ISO_TO_NAME: Dict[str, str] = {
    "en": "English", "hi": "Hindi", "es": "Spanish", "fr": "French", "de": "German", "bn": "Bengali",
    "ta": "Tamil", "te": "Telugu", "ml": "Malayalam", "mr": "Marathi", "pa": "Punjabi", "gu": "Gujarati",
    "ur": "Urdu", "ar": "Arabic", "th": "Thai", "zh-cn": "Chinese (Simplified)", "zh-tw": "Chinese (Traditional)",
    "ja": "Japanese", "ko": "Korean", "pt": "Portuguese", "it": "Italian", "ru": "Russian", "uk": "Ukrainian",
    "tr": "Turkish", "fa": "Persian", "sw": "Swahili", "nl": "Dutch", "sv": "Swedish", "no": "Norwegian",
    "da": "Danish", "fi": "Finnish", "pl": "Polish", "ro": "Romanian", "cs": "Czech", "hu": "Hungarian",
}

def lang_full_name(code: str) -> str:
    return ISO_TO_NAME.get((code or "").lower(), code or "Unknown")

ISO_TO_NLTK_STOP: Dict[str, str] = {
    "en": "english", "es": "spanish", "fr": "french", "de": "german", "pt": "portuguese",
    "it": "italian", "ru": "russian", "ar": "arabic", "tr": "turkish", "nl": "dutch",
    "sv": "swedish", "no": "norwegian", "da": "danish", "fi": "finnish", "pl": "polish",
    "ro": "romanian", "cs": "czech", "hu": "hungarian",
}

# ---------------------- HELPERS ----------------------
def get_stopwords(lang_code: str) -> set:
    key = ISO_TO_NLTK_STOP.get((lang_code or "").lower(), "english")
    try:
        return set(stopwords.words(key))
    except Exception:
        return set(stopwords.words("english"))

def sent_tokenize_safe(text: str, lang_code: str) -> List[str]:
    lang_key = {
        "en": "english", "es": "spanish", "fr": "french", "de": "german", "pt": "portuguese",
        "it": "italian", "nl": "dutch", "sv": "swedish", "no": "norwegian", "da": "danish",
        "fi": "finnish", "tr": "turkish", "sl": "slovene",
    }.get((lang_code or "").lower(), "english")

    try:
        sents = sent_tokenize(text, language=lang_key)
        return [s.strip() for s in sents if len(s.strip()) > 1]
    except Exception:
        parts = re.split(r"(?<=[.!?])\s+", text)
        return [p.strip() for p in parts if len(p.strip()) > 1]

def word_tokenize_simple(text: str) -> List[str]:
    return [w.lower() for w in re.findall(r"\w+", text, flags=re.UNICODE)]

def normalize_whitespace(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def _detect_language(s: str) -> str:
    try:
        code = detect(s)
    except Exception:
        code = "en"
    return (code or "en").lower()

def translate_to_english(text: str, src_lang: str) -> str:
    if not text.strip():
        return text
    if TRANSLATE_FN is None:
        return text
    try:
        return TRANSLATE_FN(text, src_lang)
    except Exception:
        return text

# ---------------------- SUMMARIZER ----------------------
def summarize_text(text: str, lang_code: str, num_sentences: int = 5) -> str:
    text = normalize_whitespace(unescape(text))
    if not text:
        return "⚠️ Please enter some text."

    sentences = sent_tokenize_safe(text, lang_code)
    if not sentences:
        return "⚠️ Not enough sentences."

    stops = get_stopwords(lang_code)
    words = word_tokenize_simple(text)

    freqs: Dict[str, float] = {}
    for w in words:
        if w in stops:
            continue
        freqs[w] = freqs.get(w, 0.0) + 1.0

    if not freqs:
        return "⚠️ No keywords were found to score the text. Try increasing input length."

    max_f = max(freqs.values())
    for k in list(freqs.keys()):
        freqs[k] = freqs[k] / max_f

    scores: Dict[str, float] = {}
    for s in sentences:
        s_words = word_tokenize_simple(s)
        score = sum(freqs.get(w, 0.0) for w in s_words)
        if score > 0:
            scores[s] = score

    if not scores:
        return sentences[0]

    k = max(1, min(num_sentences, len(sentences)))
    top = set(heapq.nlargest(k, scores, key=scores.get))
    ordered = [s for s in sentences if s in top]
    return " ".join(ordered) if ordered else sentences[0]

# ---------------------- FETCH URL ----------------------
@st.cache_data(show_spinner=False, ttl=600)
def fetch_url_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        html = resp.read()
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    article = soup.find("article")
    if article:
        parts = [p.get_text(" ", strip=True) for p in article.find_all("p")]
        text = " ".join(parts)
        if text.strip():
            return normalize_whitespace(text)
    paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    text = " ".join(paras) if paras else soup.get_text(" ", strip=True)
    return normalize_whitespace(text)

# ---------------------- UI ----------------------
st.markdown(
    """
    <div style='text-align:center'>
        <h1>📚 Universal Text Summarizer</h1>
        <p>Paste <b>Text</b> or a <b>URL</b>. I’ll detect the language, summarize it, and (optionally) translate the summary to English.</p>
    </div>
    """,
    unsafe_allow_html=True
)

with st.sidebar:
    st.subheader("Settings")
    summary_len = st.slider("Summary length (sentences)", 1, 50, 5, 1)
    translate = st.checkbox("Translate summary to English", value=True)
    st.write("---")
    st.caption(f"Translator backend: **{TRANSLATOR_BACKEND or 'none (disabled)'}**")
    st.caption("Tip: If translation mirrors original text, your network may block translator services.")

tabs = st.tabs(["🖊 Summarize Text", "🌐 Summarize URL"])

# ---- TEXT TAB ----
with tabs[0]:
    st.subheader("Summarize Text")
    text_input = st.text_area("Input Text", height=220, placeholder="Paste text in any language…")
    if st.button("Summarize Text", type="primary"):
        if not text_input.strip():
            st.warning("Please paste some text.")
        else:
            lang_code = _detect_language(text_input)
            lang_name = lang_full_name(lang_code)
            st.write(f"**Detected Language:** {lang_name} (`{lang_code}`)")
            summary = summarize_text(text_input, lang_code, summary_len)
            st.text_area("Summary (Original Language)", summary, height=180)
            eng = translate_to_english(summary, lang_code) if translate else summary
            st.text_area("Summary (English)", eng, height=180)

            # Downloads
            col1, col2 = st.columns(2)
            with col1:
                st.download_button(
                    "Download Original-Language Summary",
                    data=summary.encode("utf-8"),
                    file_name="summary_original.txt",
                    mime="text/plain",
                )
            with col2:
                st.download_button(
                    "Download English Summary",
                    data=eng.encode("utf-8"),
                    file_name="summary_english.txt",
                    mime="text/plain",
                )

# ---- URL TAB ----
with tabs[1]:
    st.subheader("Summarize URL")
    url_input = st.text_input("URL", placeholder="https://example.com/article")
    if st.button("Summarize URL", type="primary"):
        if not url_input.strip():
            st.warning("Please enter a URL.")
        else:
            with st.spinner("Fetching and parsing the page…"):
                try:
                    page_text = fetch_url_text(url_input)
                except Exception as e:
                    st.error(f"Error fetching URL: {e}")
                    page_text = ""

            if not page_text:
                st.warning("No readable text found on that page.")
            else:
                lang_code = _detect_language(page_text)
                lang_name = lang_full_name(lang_code)
                st.write(f"**Detected Language:** {lang_name} (`{lang_code}`)")
                summary = summarize_text(page_text, lang_code, summary_len)
                st.text_area("Summary (Original Language)", summary, height=180)
                eng = translate_to_english(summary, lang_code) if translate else summary
                st.text_area("Summary (English)", eng, height=180)

                # Downloads
                col1, col2 = st.columns(2)
                with col1:
                    st.download_button(
                        "Download Original-Language Summary",
                        data=summary.encode("utf-8"),
                        file_name="summary_original.txt",
                        mime="text/plain",
                    )
                with col2:
                    st.download_button(
                        "Download English Summary",
                        data=eng.encode("utf-8"),
                        file_name="summary_english.txt",
                        mime="text/plain",
                    )

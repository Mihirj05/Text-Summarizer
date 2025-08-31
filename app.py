import gradio as gr
import re
import heapq
import urllib.request
from bs4 import BeautifulSoup

# NLTK setup
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize, word_tokenize

# Ensure required NLTK resources are present
def _ensure_nltk():
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt", quiet=True)
    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:
        nltk.download("stopwords", quiet=True)

_ensure_nltk()

# Translation + detection
from deep_translator import GoogleTranslator
from langdetect import detect

# -------- Language name mapping (ISO -> Full Name) --------
ISO_TO_NAME = {
    "en":"English","hi":"Hindi","es":"Spanish","fr":"French","de":"German","bn":"Bengali",
    "ta":"Tamil","te":"Telugu","ml":"Malayalam","mr":"Marathi","pa":"Punjabi","gu":"Gujarati",
    "ur":"Urdu","ar":"Arabic","th":"Thai","zh-cn":"Chinese (Simplified)","zh-tw":"Chinese (Traditional)",
    "ja":"Japanese","ko":"Korean","pt":"Portuguese","it":"Italian","ru":"Russian","uk":"Ukrainian",
    "tr":"Turkish","fa":"Persian","sw":"Swahili"
}

def lang_full_name(code: str) -> str:
    c = (code or "").lower()
    return ISO_TO_NAME.get(c, c if c else "Unknown")

# -------- Helpers --------
def detect_language_code(text: str) -> str:
    try:
        return detect(text).lower()
    except Exception:
        return "en"  # fallback to English

def translate(text: str, src: str, tgt: str) -> str:
    return GoogleTranslator(source=src, target=tgt).translate(text)

# -------- Core summarizer (English) --------
def summarize_english_text(english_text: str, num_sentences: int = 5) -> str:
    if not english_text or not english_text.strip():
        return "⚠️ Please enter some text."

    text = re.sub(r'\[[0-9]*\]', ' ', english_text)
    text = re.sub(r'\s+', ' ', text)

    sentence_list = sent_tokenize(text)
    if not sentence_list:
        return "⚠️ Not enough sentences to summarize."

    formatted_text = re.sub(r'[^a-zA-Z\s]', ' ', text.lower())
    stop_words = set(stopwords.words("english"))
    words = word_tokenize(formatted_text, language="english")

    word_frequencies = {}
    for w in words:
        if w not in stop_words and w.strip():
            word_frequencies[w] = word_frequencies.get(w, 0) + 1

    if not word_frequencies:
        return "⚠️ Not enough meaningful words to summarize."

    max_frequency = max(word_frequencies.values())
    for w in list(word_frequencies.keys()):
        word_frequencies[w] /= max_frequency

    sentence_scores = {}
    for sent in sentence_list:
        for w in word_tokenize(sent.lower(), language="english"):
            if w in word_frequencies:
                sentence_scores[sent] = sentence_scores.get(sent, 0) + word_frequencies[w]

    k = max(1, min(int(num_sentences), len(sentence_list), 50))
    summary_sentences = heapq.nlargest(k, sentence_scores, key=sentence_scores.get)
    return " ".join(summary_sentences)

# -------- Pipelines --------
def pipeline_text(text: str, num_sentences: int):
    if not text or not text.strip():
        return "Unknown", "⚠️ Please enter some text.", "⚠️ Please enter some text."

    src_code = detect_language_code(text)
    src_name = lang_full_name(src_code)

    # Translate entire input to English -> summarize
    try:
        english_text = translate(text, src="auto", tgt="en")
    except Exception as e:
        msg = f"⚠️ Translation to English failed: {e}"
        return src_name, msg, msg

    english_summary = summarize_english_text(english_text, num_sentences)

    # Translate summary back to input language (summary in main input language)
    try:
        summary_in_input_lang = translate(english_summary, src="en", tgt=src_code)
    except Exception:
        summary_in_input_lang = english_summary  # fallback if back-translation fails

    # Also provide English summary (requested to be at the end)
    return src_name, summary_in_input_lang, english_summary

def pipeline_url(url: str, num_sentences: int):
    if not url or not url.strip():
        return "Unknown", "⚠️ Please enter a URL.", "⚠️ Please enter a URL."
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            article = response.read()
        parsed = BeautifulSoup(article, 'html.parser')
        paragraphs = parsed.find_all('p')
        article_text = " ".join([p.get_text(separator=" ", strip=True) for p in paragraphs if p.get_text(strip=True)])
        if not article_text.strip():
            return "Unknown", "⚠️ Could not extract readable text from the page.", "⚠️ Could not extract readable text from the page."
        return pipeline_text(article_text, num_sentences)
    except Exception as e:
        msg = f"⚠️ Error fetching article: {e}"
        return "Unknown", msg, msg

# -------- Gradio UI --------
custom_css = """
.gradio-container { background: linear-gradient(to right, #87CEEB, #E0FFFF) !important; }
h1 { font-family: 'Trebuchet MS', sans-serif; font-size: 2.3em !important; font-weight: 800; color: #003366; text-align: center; text-shadow: 1px 1px 3px #ffffff; }
"""

with gr.Blocks(css=custom_css, title="Text Summarizer") as demo:
    gr.HTML("<div style='margin:20px 0; text-align:center;'><h1>📝 Text Summarizer</h1></div>")
    gr.Markdown(
        "<div style='text-align:center; font-weight:600; font-size:16px; margin:12px 0;'>"
        "Paste Text or a URL in <b>Any Language</b>. It’ll detect the language, summarize in that language, and also provide an English version at the end."
        "<br>"
        "</div>"
    )

    with gr.Tabs():
        with gr.Tab("✍️ Summarize Text"):
            text_input = gr.Textbox(lines=10, placeholder="Paste your text here (any language)…")
            num_sentences1 = gr.Slider(1, 50, value=5, step=1, label="Summary length (sentences)")
            btn1 = gr.Button("✨ Summarize")
            detected_lang1 = gr.Textbox(label="Detected Language", interactive=False)
            final_summary1 = gr.Textbox(label="Summary (Input Language)", lines=8)
            english_summary1 = gr.Textbox(label="Summary (English)", lines=8)

        with gr.Tab("🔗 Summarize from URL"):
            url_input = gr.Textbox(lines=1, placeholder="Paste an article/Wikipedia URL…")
            num_sentences2 = gr.Slider(1, 50, value=5, step=1, label="Summary length (sentences)")
            btn2 = gr.Button("🌐 Summarize Link")
            detected_lang2 = gr.Textbox(label="Detected Language", interactive=False)
            final_summary2 = gr.Textbox(label="Summary (Input Language)", lines=8)
            english_summary2 = gr.Textbox(label="Summary (English)", lines=8)

    btn1.click(
        fn=pipeline_text,
        inputs=[text_input, num_sentences1],
        outputs=[detected_lang1, final_summary1, english_summary1]
    )
    btn2.click(
        fn=pipeline_url,
        inputs=[url_input, num_sentences2],
        outputs=[detected_lang2, final_summary2, english_summary2]
    )

if __name__ == "__main__":
    # On Spaces, share=True is not required. Locally, it will print a public link if possible.
    demo.launch(share=True)

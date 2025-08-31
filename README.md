
# 📝 Text Summarizer (Multilingual) — Gradio App

This is the exact app you asked for: paste text or a URL in **any language** → it detects the language, translates to English, **summarizes**, then translates the summary **back to the original language** and also shows the **English summary**.

## 🚀 One‑click hosting (Public Website) via **Hugging Face Spaces**

1. Create a free account at Hugging Face.
2. Go to **Spaces** → **New Space** → choose **Gradio** + **Public**.
3. Upload these three files:
   - `app.py`
   - `requirements.txt`
   - `README.md` (optional, for the Space page)
4. Click **Commit**. The Space will build and then give you a **public URL** like:
   `https://huggingface.co/spaces/<your-username>/<space-name>`

> Tip: If the first load complains about NLTK data, the app automatically downloads `punkt` and `stopwords` at startup—just wait for the initial boot.

## ✅ Features
- Language detection (`langdetect`)
- Translation (`deep-translator` → Google Translate)
- URL scraping (BeautifulSoup)
- Extractive summarization (frequency-based)
- NLTK auto-setup for `punkt` + `stopwords`

## 🧪 Run locally
```bash
pip install -r requirements.txt
python app.py
```
You’ll see a local URL and a **shareable public link** in the console.

## 🔐 Notes
- Free Google Translate via `deep-translator` has rate limits. For heavy use, consider a paid translation API and swap the `translate()` function.
- Some websites block scraping; URL mode may fail there.

Enjoy!

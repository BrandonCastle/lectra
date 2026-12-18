# Lectra

An AI study assistant for course books and lecture notes. Upload a PDF, then:

- **Ask questions** in a chat, with follow-ups and page citations
- **Summarize** a page range
- **Practice quizzes** you answer by clicking, with explanations and sources

Answers are grounded in the uploaded material. Turn on **Course only** to restrict answers to it.

## Setup (Windows PowerShell)

```powershell
git clone <repo-url>
cd <repo-folder>
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Get your own free Gemini key

1. Go to https://aistudio.google.com and create an API key.
2. Never put the key in the code or commit it.

## Run

Set the key and model in the same terminal (each person uses their own key):

```powershell
$env:GEMINI_API_KEY="your key"
$env:GEMINI_MODEL="gemini-3.5-flash-lite"
streamlit run app.py
```

To see which model names your key can use, run `python list_models.py`.

Then open http://localhost:8501 and upload a PDF in the sidebar. The database
(`db/` folder) is created locally and is not shared through GitHub.

## Optional: add a book from the command line

```powershell
python ingest.py yourbook.pdf --book "Book Name" --start 20 --end 40
```

Add `--vision` to also describe figures and formulas (uses more API quota).

## Troubleshooting

- `AttributeError ... enable_truncation`: run `pip install --upgrade chromadb tokenizers`
- `KeyError: GEMINI_API_KEY`: set the key in the same terminal that runs Streamlit
- `404 model not found`: pick another model name from `python list_models.py`
- `503` or `429`: Google is busy or the free quota is used up; wait and retry
- `getaddrinfo failed`: network or VPN problem
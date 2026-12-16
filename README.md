# DocMind: chat with your PDFs

A Streamlit app that lets you ask questions about your PDFs and get answers with
page-level sources, and also checks how well a resume matches a job description.
Built with Python, Streamlit and the Google Gemini API.

**Live demo:** https://docmind-sathwika.streamlit.app/

## Features
- **Chat with several PDFs at once**, with follow-up questions that remember the conversation
- **Cited answers**: every answer lists the file, page and relevance score of its sources
- **Streaming answers**, so text appears as it is written
- **Summaries** (TL;DR, key points, important terms) and **suggested questions**
- **Answer styles**: balanced, concise, detailed, or "explain like I'm 15"
- **Resume screener**: match score, strengths, missing keywords and concrete improvements
- **Interview practice**: likely technical, project and behavioural questions with tips
- **Download** the chat or the resume report as Markdown

## How it works (RAG)
1. Extract text from each PDF page (`pypdf`)
2. Split pages into overlapping chunks, keeping file name and page number
3. Embed every chunk with Gemini embeddings
4. Embed the question, then find the closest chunks with cosine similarity (NumPy)
5. Send only those chunks plus the question to Gemini, which answers from them

## Project structure
```
app.py            Streamlit user interface
core.py           PDF handling, retrieval, prompts (no UI code, easy to test)
requirements.txt  Python dependencies
.streamlit/       Theme settings
```

## Run locally
```bash
python -m venv venv
venv\Scripts\activate           # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Get a free API key from [Google AI Studio](https://aistudio.google.com) and paste it
in the sidebar, or create `.streamlit/secrets.toml` containing:
```
GEMINI_API_KEY = "your-key-here"
```
Never commit your real key. `secrets.toml` is already in `.gitignore`.

## Tech stack
Python, Streamlit, Google Gemini API, NumPy, pypdf

## Limitations
- Scanned PDFs (images without text) are not supported
- Free API tiers have rate limits, so very large PDFs may index slowly
- Answers can be wrong, so check the sources

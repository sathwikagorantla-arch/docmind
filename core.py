"""Core logic for DocMind. No Streamlit code lives here, so it is easy to test."""
import json
import re
import time

import numpy as np
from pypdf import PdfReader

# Model names change over time. If you get a "model not found" error, check the
# current names in Google AI Studio and update them here (or in the sidebar).
DEFAULT_GEN_MODEL = "gemini-flash-latest"  # auto-updating alias; or use e.g. "gemini-3.8-flash"
EMBED_MODEL = "gemini-embedding-001"

CHUNK_SIZE = 1000      # characters per chunk
CHUNK_OVERLAP = 150    # characters shared between neighbouring chunks
EMBED_BATCH = 50       # chunks embedded per API call
MAX_PROMPT_CHARS = 12000

STYLES = {
    "Balanced": "Answer clearly in a short paragraph or a few bullet points.",
    "Concise": "Answer in at most 3 sentences.",
    "Detailed": "Give a thorough, well-structured answer. Use bullet points where helpful.",
    "Explain like I'm 15": "Explain in very simple words and add one short everyday analogy.",
}


# ---------- PDF handling ----------
def extract_pages(file):
    """Return a list of (page_number, text) for every page in the PDF."""
    reader = PdfReader(file)
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


def chunk_pages(pages, source, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Split each page into overlapping chunks, remembering file name and page."""
    chunks = []
    for page_no, text in pages:
        text = " ".join(text.split())  # collapse whitespace
        start = 0
        while start < len(text):
            piece = text[start:start + size]
            if piece.strip():
                chunks.append({"source": source, "page": page_no, "text": piece})
            if start + size >= len(text):
                break
            start += size - overlap
    return chunks


def sample_text(chunks, max_chars=MAX_PROMPT_CHARS):
    """Pick chunks spread evenly across the documents, up to max_chars."""
    if not chunks:
        return ""
    n_keep = max(1, max_chars // CHUNK_SIZE)
    if len(chunks) > n_keep:
        idx = sorted(set(np.linspace(0, len(chunks) - 1, n_keep).astype(int).tolist()))
        chunks = [chunks[i] for i in idx]
    return "\n\n".join(f"[{c['source']}, page {c['page']}]\n{c['text']}" for c in chunks)[:max_chars]


# ---------- Gemini helpers ----------
def is_rate_limit(err):
    msg = str(err)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg.upper()


def embed_texts(client, texts, task_type, on_progress=None):
    """Embed a list of texts and return a normalised (n, dim) numpy array."""
    from google.genai import types

    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = texts[i:i + EMBED_BATCH]
        for attempt in range(4):  # retry only when we hit a rate limit
            try:
                resp = client.models.embed_content(
                    model=EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(task_type=task_type),
                )
                vectors.extend(e.values for e in resp.embeddings)
                break
            except Exception as e:
                if attempt == 3 or not is_rate_limit(e):
                    raise
                time.sleep(2 ** (attempt + 1))
        if on_progress:
            on_progress(min(1.0, (i + len(batch)) / len(texts)))
        time.sleep(0.2)
    arr = np.array(vectors, dtype=np.float32)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True) + 1e-10
    return arr


def retrieve(client, question, chunks, vectors, k=4):
    """Return the k chunks most similar to the question, best first."""
    q = embed_texts(client, [question], "RETRIEVAL_QUERY")[0]
    scores = vectors @ q  # cosine similarity (vectors are normalised)
    top = np.argsort(scores)[::-1][:k]
    return [{**chunks[i], "score": float(scores[i])} for i in top]


def _config(temperature, json_mode=False):
    from google.genai import types

    kwargs = {"temperature": temperature}
    if json_mode:
        kwargs["response_mime_type"] = "application/json"
    return types.GenerateContentConfig(**kwargs)


def generate(client, model, prompt, temperature=0.2, json_mode=False):
    resp = client.models.generate_content(
        model=model, contents=prompt, config=_config(temperature, json_mode)
    )
    return resp.text or ""


def stream_generate(client, model, prompt, temperature=0.2):
    """Yield the answer piece by piece so the UI can show it as it is written."""
    stream = client.models.generate_content_stream(
        model=model, contents=prompt, config=_config(temperature)
    )
    for chunk in stream:
        if chunk.text:
            yield chunk.text


def list_models(client):
    """Names of the models this API key can use to generate text."""
    names = []
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or []
        name = (m.name or "").replace("models/", "")
        if "generateContent" in actions and not any(
                x in name for x in ("embedding", "tts", "image", "live", "audio")):
            names.append(name)
    return sorted(set(names))


# ---------- Prompts ----------
def build_qa_prompt(question, hits, style, history):
    context = "\n\n".join(
        f"[Source: {h['source']}, page {h['page']}]\n{h['text']}" for h in hits
    )
    convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history[-6:])
    return (
        "You answer questions about the user's documents using ONLY the context below.\n"
        "If the answer is not in the context, say you could not find it in the documents.\n"
        "Cite where you found things like (file name, p. 3).\n"
        f"Style: {STYLES.get(style, STYLES['Balanced'])}\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"CONVERSATION SO FAR:\n{convo or '(none)'}\n\n"
        f"QUESTION: {question}"
    )


def parse_json(text):
    """Parse JSON from a model reply, tolerating code fences and extra text."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except Exception:
        start, end = t.find("{"), t.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(t[start:end + 1])
            except Exception:
                pass
    return None


def _str_list(value):
    return [str(x) for x in value] if isinstance(value, list) else []


def normalize_report(data):
    try:
        score = int(float(data.get("score", 0)))
    except Exception:
        score = 0
    return {
        "score": max(0, min(100, score)),
        "summary": str(data.get("summary", "")),
        "strengths": _str_list(data.get("strengths")),
        "missing_keywords": _str_list(data.get("missing_keywords")),
        "improvements": _str_list(data.get("improvements")),
    }


def screen_resume(client, model, resume_text, job_description, temperature=0.3):
    """Compare a resume with a job description. Returns a report dict or None."""
    prompt = (
        "You are an experienced technical recruiter. Compare the resume with the job "
        "description and reply with JSON only, in exactly this shape:\n"
        '{"score": <integer 0-100>, "summary": "<2 sentences>", '
        '"strengths": ["..."], "missing_keywords": ["..."], "improvements": ["..."]}\n'
        "Give 3-5 strengths, up to 8 missing keywords or skills, and 3-5 concrete "
        "improvements (reworded bullets, sections to add). Be honest and never invent "
        "experience the resume does not show.\n\n"
        f"JOB DESCRIPTION:\n{job_description[:MAX_PROMPT_CHARS]}\n\n"
        f"RESUME:\n{resume_text[:MAX_PROMPT_CHARS]}"
    )
    data = parse_json(generate(client, model, prompt, temperature, json_mode=True))
    return normalize_report(data) if isinstance(data, dict) else None


def interview_questions(client, model, resume_text, job_description, temperature=0.5):
    """Generate likely interview questions. Returns a list of dicts."""
    prompt = (
        "You are an interviewer preparing for this role. Using the job description and "
        "the candidate's resume, write 8 likely interview questions as JSON only:\n"
        '{"questions": [{"type": "Technical|Project|Behavioural", "question": "...", '
        '"tip": "<one-line tip on how to answer well>"}]}\n\n'
        f"JOB DESCRIPTION:\n{job_description[:MAX_PROMPT_CHARS]}\n\n"
        f"RESUME:\n{resume_text[:MAX_PROMPT_CHARS]}"
    )
    data = parse_json(generate(client, model, prompt, temperature, json_mode=True))
    items = data.get("questions") if isinstance(data, dict) else None
    out = []
    for q in items or []:
        if isinstance(q, dict) and q.get("question"):
            out.append({
                "type": str(q.get("type", "General")),
                "question": str(q["question"]),
                "tip": str(q.get("tip", "")),
            })
    return out


def summarize(client, model, chunks, temperature=0.3):
    prompt = (
        "Summarise the documents below in Markdown with these parts:\n"
        "**TL;DR** (2 sentences), **Key points** (5 bullets), **Important terms** (a short list).\n"
        "Use only the text provided.\n\n" + sample_text(chunks)
    )
    return generate(client, model, prompt, temperature)


def suggest_questions(client, model, chunks, temperature=0.6):
    prompt = (
        "Read the text below and suggest 4 interesting questions a reader could ask about it. "
        'Reply with JSON only: {"questions": ["...", "..."]}\n\n' + sample_text(chunks)
    )
    data = parse_json(generate(client, model, prompt, temperature, json_mode=True))
    items = data.get("questions") if isinstance(data, dict) else None
    return [str(q) for q in (items or [])][:4]


# ---------- Exports and errors ----------
def chat_to_markdown(messages):
    lines = ["# DocMind chat", ""]
    for m in messages:
        who = "You" if m["role"] == "user" else "DocMind"
        lines += [f"**{who}:** {m['content']}", ""]
        for s in m.get("sources", []):
            lines.append(f"- source: {s['source']}, page {s['page']}")
        if m.get("sources"):
            lines.append("")
    return "\n".join(lines)


def report_to_markdown(report, interview=None):
    lines = ["# Resume match report", "", f"**Match score:** {report['score']}/100", "",
             report["summary"], "", "## Strengths"]
    lines += [f"- {s}" for s in report["strengths"]]
    lines += ["", "## Missing keywords"] + [f"- {s}" for s in report["missing_keywords"]]
    lines += ["", "## Suggested improvements"] + [f"- {s}" for s in report["improvements"]]
    if interview:
        lines += ["", "## Interview practice"]
        for i, q in enumerate(interview, 1):
            lines += [f"{i}. **[{q['type']}]** {q['question']}", f"   - Tip: {q['tip']}"]
    return "\n".join(lines)


def friendly_error(err):
    msg = str(err)
    low = msg.lower()
    if is_rate_limit(err) or "quota" in low:
        return "Rate limit or free quota reached. Wait a minute and try again, or use a smaller PDF."
    if "api key" in low or "api_key" in low or "401" in msg or "403" in msg:
        return "The API key was rejected. Check that you pasted the full key correctly."
    if "404" in msg or "not found" in low:
        return ("Model not found. Open **Find available models** in the sidebar to see which "
                f"model names your key can use, then type one into the Model box.\n\nDetails: {msg[:300]}")
    return f"Something went wrong: {msg}"

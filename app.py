"""DocMind: chat with your PDFs and screen your resume, powered by Google Gemini."""
import html
import os

import streamlit as st

import core

st.set_page_config(page_title="DocMind", page_icon="📄", layout="wide")

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
.hero {background: linear-gradient(135deg, #7C5CFC 0%, #00B8D9 100%);
       border-radius: 18px; padding: 1.6rem 2rem; margin-bottom: 1.2rem;}
.hero-title {font-size: 2.2rem; font-weight: 800; color: #fff; line-height: 1.2;}
.hero-sub {font-size: 1.05rem; color: #fff; opacity: .95; margin-top: .3rem;}
.chip {display: inline-block; padding: 4px 12px; margin: 4px 6px 4px 0; border-radius: 999px;
       font-size: .85rem; background: rgba(124,92,252,.15); border: 1px solid rgba(124,92,252,.55);}
.chip.warn {background: rgba(255,171,0,.12); border-color: rgba(255,171,0,.6);}
.card {border: 1px solid rgba(128,128,128,.25); background: rgba(124,92,252,.06);
       border-radius: 14px; padding: .9rem 1.1rem; height: 100%;}
.card-title {font-weight: 700; margin-bottom: .25rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

for key, default in {"messages": [], "summary": None, "suggestions": [],
                     "report": None, "interview": None}.items():
    st.session_state.setdefault(key, default)


# ---------- helpers ----------
def secret_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        key = None
    return key or os.getenv("GEMINI_API_KEY")


@st.cache_resource(show_spinner="Connecting to Gemini...")
def get_client(api_key):
    from google import genai  # imported late so the page can appear first
    return genai.Client(api_key=api_key)


def chips(items, warn=False):
    cls = "chip warn" if warn else "chip"
    return "".join(f'<span class="{cls}">{html.escape(str(i))}</span>' for i in items)


def card(title, body):
    return f'<div class="card"><div class="card-title">{title}</div>{body}</div>'


def render_sources(sources):
    with st.expander(f"📚 Sources ({len(sources)})"):
        for s in sources:
            st.markdown(f"**{s['source']}** · page {s['page']} · relevance {s['score']:.2f}")
            text = s["text"]
            st.caption(text[:350] + ("…" if len(text) > 350 else ""))


def index_files(client, files):
    """Read every PDF, split it into chunks and embed them."""
    chunks, n_pages, skipped = [], 0, []
    for f in files:
        pages = core.extract_pages(f)
        n_pages += len(pages)
        file_chunks = core.chunk_pages(pages, f.name)
        if not file_chunks:
            skipped.append(f.name)
        chunks.extend(file_chunks)
    if not chunks:
        raise ValueError("No readable text found. These may be scanned PDFs (images only).")
    bar = st.progress(0.0, text="Reading and indexing your documents...")
    vectors = core.embed_texts(
        client, [c["text"] for c in chunks], "RETRIEVAL_DOCUMENT",
        on_progress=lambda p: bar.progress(p, text="Reading and indexing your documents..."),
    )
    bar.empty()
    return chunks, vectors, n_pages, skipped


# ---------- chat tab ----------
def render_chat_tab(client, model, style, temperature, top_k):
    files = st.file_uploader("Upload one or more PDFs", type="pdf",
                             accept_multiple_files=True, key="chat_files")
    if not files:
        c1, c2, c3 = st.columns(3)
        c1.markdown(card("💬 Ask anything", "Chat with several PDFs at once, "
                         "with follow-up questions that remember the conversation."), unsafe_allow_html=True)
        c2.markdown(card("📚 Cited answers", "Every answer shows the file and page "
                         "it came from, so you can verify it."), unsafe_allow_html=True)
        c3.markdown(card("📝 Summaries", "Get a TL;DR, key points and suggested "
                         "questions in one click."), unsafe_allow_html=True)
        st.write("")
        st.info("Upload a PDF above to get started.")
        return

    sig = tuple((f.name, f.size) for f in files)
    if st.session_state.get("sig") != sig:
        try:
            chunks, vectors, n_pages, skipped = index_files(client, files)
        except Exception as e:
            st.error(core.friendly_error(e))
            return
        st.session_state.update(sig=sig, chunks=chunks, vectors=vectors, n_pages=n_pages,
                                skipped=skipped, messages=[], summary=None, suggestions=[])

    chunks, vectors = st.session_state.chunks, st.session_state.vectors
    m1, m2, m3 = st.columns(3)
    m1.metric("Documents", len(files))
    m2.metric("Pages", st.session_state.n_pages)
    m3.metric("Passages indexed", len(chunks))
    if st.session_state.skipped:
        st.warning("No text found in: " + ", ".join(st.session_state.skipped))

    b1, b2, b3 = st.columns(3)
    if b1.button("📝 Summarize"):
        try:
            with st.spinner("Summarizing..."):
                st.session_state.summary = core.summarize(client, model, chunks, temperature)
        except Exception as e:
            st.error(core.friendly_error(e))
    if b2.button("💡 Suggest questions"):
        try:
            with st.spinner("Thinking of questions..."):
                st.session_state.suggestions = core.suggest_questions(client, model, chunks)
        except Exception as e:
            st.error(core.friendly_error(e))
    if b3.button("🧹 Clear chat"):
        st.session_state.messages = []
        st.rerun()

    if st.session_state.summary:
        with st.expander("📝 Summary", expanded=True):
            st.markdown(st.session_state.summary)
    if st.session_state.suggestions:
        st.caption("Try asking:")
        for i, q in enumerate(st.session_state.suggestions):
            if st.button(q, key=f"sugg_{i}"):
                st.session_state.pending = q
                st.rerun()

    st.divider()
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                render_sources(m["sources"])

    typed = st.chat_input("Ask something about your documents...")
    question = typed or st.session_state.pop("pending", None)
    if question:
        history = list(st.session_state.messages)
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                hits = core.retrieve(client, question, chunks, vectors, top_k)
                prompt = core.build_qa_prompt(question, hits, style, history)
                reply = st.write_stream(core.stream_generate(client, model, prompt, temperature))
                sources = [{"source": h["source"], "page": h["page"],
                            "score": h["score"], "text": h["text"]} for h in hits]
                render_sources(sources)
                st.session_state.messages.append(
                    {"role": "assistant", "content": reply, "sources": sources})
            except Exception as e:
                msg = core.friendly_error(e)
                st.error(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})

    if st.session_state.messages:
        st.download_button("⬇️ Download chat", core.chat_to_markdown(st.session_state.messages),
                           file_name="docmind_chat.md", mime="text/markdown")


# ---------- resume tab ----------
def get_resume_text(file):
    key = (file.name, file.size)
    if st.session_state.get("resume_key") != key:
        pages = core.extract_pages(file)
        st.session_state.update(resume_key=key, resume_txt=" ".join(t for _, t in pages),
                                report=None, interview=None)
    return st.session_state.resume_txt


def render_resume_tab(client, model, temperature):
    left, right = st.columns(2)
    with left:
        resume_file = st.file_uploader("Your resume (PDF)", type="pdf", key="resume_file")
    with right:
        jd = st.text_area("Job description", height=170,
                          placeholder="Paste the job description here...")
    b1, b2, _ = st.columns([1, 1, 2])
    analyse = b1.button("🔍 Analyse match", type="primary")
    prep = b2.button("🎤 Interview questions")

    if analyse or prep:
        if not resume_file or not jd.strip():
            st.warning("Please upload your resume and paste a job description first.")
        else:
            try:
                text = get_resume_text(resume_file)
                if not text.strip():
                    st.error("No text found in the resume PDF. Is it a scanned image?")
                elif analyse:
                    with st.spinner("Analysing your resume..."):
                        report = core.screen_resume(client, model, text, jd)
                    if report is None:
                        st.error("Couldn't read the AI's reply. Please try again.")
                    st.session_state.report = report
                else:
                    with st.spinner("Preparing interview questions..."):
                        st.session_state.interview = core.interview_questions(client, model, text, jd)
                    if not st.session_state.interview:
                        st.error("Couldn't generate questions. Please try again.")
            except Exception as e:
                st.error(core.friendly_error(e))

    report = st.session_state.report
    if report:
        st.divider()
        s1, s2 = st.columns([1, 2])
        s1.metric("Match score", f"{report['score']}/100")
        s2.progress(report["score"] / 100)
        s2.write(report["summary"])
        c1, c2 = st.columns(2)
        c1.markdown(card("✅ Strengths", "".join(
            f"<div>• {html.escape(s)}</div>" for s in report["strengths"])), unsafe_allow_html=True)
        c2.markdown(card("⚠️ Missing keywords", chips(report["missing_keywords"], warn=True)),
                    unsafe_allow_html=True)
        st.write("")
        st.markdown("#### 🛠️ Suggested improvements")
        for s in report["improvements"]:
            st.markdown(f"- {s}")

    interview = st.session_state.interview
    if interview:
        st.divider()
        st.markdown("#### 🎤 Interview practice")
        for i, q in enumerate(interview, 1):
            with st.expander(f"{i}. [{q['type']}] {q['question']}"):
                st.markdown(f"**Tip:** {q['tip']}")

    if report:
        st.download_button("⬇️ Download report", core.report_to_markdown(report, interview),
                           file_name="resume_report.md", mime="text/markdown")


# ---------- layout ----------
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    if not secret_key():
        st.text_input("Gemini API key", type="password", key="typed_key",
                      help="Free key from Google AI Studio. It is not saved anywhere.")
    model = st.text_input("Model", value=core.DEFAULT_GEN_MODEL)
    with st.expander("🔎 Find available models"):
        current_key = secret_key() or st.session_state.get("typed_key")
        if st.button("List models for my key"):
            if not current_key:
                st.warning("Enter your API key first.")
            else:
                try:
                    st.session_state.model_list = core.list_models(get_client(current_key))
                except Exception as e:
                    st.error(core.friendly_error(e))
        if st.session_state.get("model_list"):
            st.caption("Copy one of these into the Model box:")
            st.code("\n".join(st.session_state.model_list[:25]))
        elif "model_list" in st.session_state:
            st.caption("No models found for this key.")
    style = st.selectbox("Answer style", list(core.STYLES))
    temperature = st.slider("Creativity", 0.0, 1.0, 0.2, 0.05)
    top_k = st.slider("Passages to retrieve", 2, 8, 4)
    st.divider()
    with st.expander("How it works"):
        st.markdown(
            "1. Text is pulled out of each PDF page\n"
            "2. Pages are split into small overlapping chunks\n"
            "3. Each chunk becomes an *embedding* (a vector of meaning)\n"
            "4. Your question is embedded too, and the closest chunks are found\n"
            "5. Gemini answers using only those chunks, and shows its sources\n\n"
            "This technique is called **RAG** (retrieval-augmented generation)."
        )

st.markdown(
    '<div class="hero"><div class="hero-title">📄 DocMind</div>'
    '<div class="hero-sub">Chat with your PDFs, get answers with sources, '
    'and see how well your resume fits a job.</div></div>',
    unsafe_allow_html=True,
)

api_key = secret_key() or st.session_state.get("typed_key")
if not api_key:
    st.info("👈 Paste your free Gemini API key in the sidebar to start.")
    st.stop()

client = get_client(api_key)
tab_chat, tab_resume = st.tabs(["💬 Chat with documents", "📝 Resume screener"])
with tab_chat:
    render_chat_tab(client, model, style, temperature, top_k)
with tab_resume:
    render_resume_tab(client, model, temperature)

st.caption("Built with Streamlit and the Gemini API · answers can be wrong, so check the sources.")

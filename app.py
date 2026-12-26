import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

st.title("AI Chatbot with RAG")
pdf = st.sidebar.file_uploader("Upload a PDF (optional)", type="pdf")

if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    st.chat_message(m["role"]).write(m["content"])

def retrieve(pdf, question):
    text = " ".join(page.extract_text() or "" for page in PdfReader(pdf).pages)
    chunks = [text[i:i + 1000] for i in range(0, len(text), 800)]
    if not chunks:
        return ""
    vectors = TfidfVectorizer().fit_transform(chunks + [question])
    scores = cosine_similarity(vectors[-1], vectors[:-1])[0]
    return "\n---\n".join(chunks[i] for i in scores.argsort()[::-1][:3])

if question := st.chat_input("Ask anything"):
    st.chat_message("user").write(question)
    context = retrieve(pdf, question) if pdf else ""
    history = "\n".join(f'{m["role"]}: {m["content"]}' for m in st.session_state.messages[-6:])

    prompt = f"""You are a helpful assistant.
Use the PDF context if it is relevant to the question.
Otherwise answer from general knowledge and say it is not from the PDF.

PDF context:
{context}

Chat history:
{history}

Question: {question}"""
    
    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"], http_options={"api_version": "v1beta"})
    answer = None
    for model in ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash"]:
        try:
            answer = client.models.generate_content(model=model, contents=prompt).text
            break
        except Exception as e:
            error = str(e)
    if answer is None:
        st.error(error)
        st.stop()
    st.chat_message("assistant").write(answer)
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    

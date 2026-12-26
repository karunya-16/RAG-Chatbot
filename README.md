# AI Chatbot with RAG

A chatbot that answers general questions and, when a PDF is uploaded, answers using content retrieved from it.

This is a rebuild of my project from the GUVI SAWiT GenAI program.

## How it works
1. The PDF text is split into overlapping chunks.
2. TF-IDF and cosine similarity find the chunks most relevant to the question.
3. Gemini generates an answer using those chunks and recent chat history.

## Tech stack
Python, Streamlit, pypdf, scikit-learn, Google Gemini API

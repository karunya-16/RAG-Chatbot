# AI Chatbot with RAG

A chatbot that answers general questions and, when a PDF is uploaded, answers using content retrieved from it.

This is a rebuild of my project from the GUVI SAWiT GenAI program.

## How it works
1. The PDF text is split into overlapping chunks.
2. TF-IDF and cosine similarity find the chunks most relevant to the question.
3. Gemini generates an answer using those chunks and recent chat history.

## Tech stack
Python, Streamlit, pypdf, scikit-learn, Google Gemini API
<img width="1366" height="768" alt="Screenshot (1094)" src="https://github.com/user-attachments/assets/825099fd-735f-4431-8ae0-1c96605d731c" />
<img width="1366" height="768" alt="Screenshot (1095)" src="https://github.com/user-attachments/assets/a6b1b022-2e5f-41a9-87f0-79e650f15955" />

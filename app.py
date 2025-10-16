import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="Medical Report Summarizer", layout="centered")
st.title("Medical Report Summarizer Demo")

st.markdown("""
Paste a medical report or clinical note below and get a concise summary of key findings.  
**Note:** This demo is for educational purposes and **not for real medical diagnosis**.
""")

# Load summarization pipeline
@st.cache_resource
def load_model():
    summarizer = pipeline("summarization", model="google/pegasus-xsum")
    return summarizer

summarizer = load_model()

# Text input
text_input = st.text_area("Paste medical report here", height=300)

if st.button("Generate Summary") and text_input.strip() != "":
    with st.spinner("Summarizing..."):
        # Summarize in chunks if input is long
        max_chunk = 1000
        summaries = []
        for i in range(0, len(text_input), max_chunk):
            chunk = text_input[i:i+max_chunk]
            summary = summarizer(chunk, max_length=150, min_length=30, do_sample=False)[0]['summary_text']
            summaries.append(summary)
        final_summary = " ".join(summaries)
    st.subheader("Summary")
    st.write(final_summary)

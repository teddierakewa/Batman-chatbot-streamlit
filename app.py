import streamlit as st
from sentence_transformers import SentenceTransformer, util
from nltk.tokenize import sent_tokenize
import nltk
import os
import random

# Download punkt tokenizer
nltk.download('punkt')

# --- 1. Page config ---
st.set_page_config(page_title="🦇 Batman Chatbot", page_icon="🦇")

# --- 2. Preprocess function ---
def preprocess(text_file):
    if not os.path.exists(text_file):
        st.error(f"File '{text_file}' not found! Place it in the same folder as app.py")
        return []

    with open(text_file, 'r', encoding='utf-8') as f:
        text = f.read()

    sentences = sent_tokenize(text)
    if len(sentences) == 0:
        st.error(f"File '{text_file}' is empty or cannot be tokenized.")
    return sentences

# --- 3. Load model ---
@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

# --- 4. Cache sentence embeddings ---
@st.cache_data
def get_sentence_embeddings(sentences):
    return model.encode(sentences, convert_to_tensor=True)

# --- 5. Batman-style responses ---
def batman_style_response(sentence):
    prefixes = [
        "Stay vigilant. ",
        "Justice never sleeps. ",
        "Gotham needs me. ",
        "Darkness falls. ",
        "I watch over Gotham. "
    ]
    return random.choice(prefixes) + sentence

# --- 6. Chatbot function ---
def chatbot(query, sentences, sentence_embeddings):
    if not sentences:
        return "No data loaded. Please check batman.txt."

    query_embedding = model.encode(query, convert_to_tensor=True)
    cosine_scores = util.cos_sim(query_embedding, sentence_embeddings)

    top_idx = cosine_scores.argmax()
    response = sentences[top_idx]

    return batman_style_response(response)

# --- 7. Streamlit main app ---
def main():
    st.title("🦇 Batman Chatbot 🦇")
    st.write("Ask anything about Batman, Gotham City, or his villains!")

    # Load text
    sentences = preprocess("batman.txt")
    if not sentences:
        return

    # Load model and embeddings
    global model
    model = load_model()
    sentence_embeddings = get_sentence_embeddings(sentences)

    # Chat interface
    user_input = st.text_input("Ask Batman anything:")
    if user_input:
        response = chatbot(user_input, sentences, sentence_embeddings)
        st.markdown(f"🦇 **Batman:** {response}")

if __name__ == "__main__":
    main()








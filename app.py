# app.py - Streamlit Web App to Serve the Vaccine Hesitancy Model
# Run: streamlit run app.py
# Requires: Streamlit, and files from train_model.py (hesitancy_model.pkl)

import os
import joblib
import re
import streamlit as st
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# --- NLTK and Text Processing ---
@st.cache_data
def download_nltk_data():
    """Downloads necessary NLTK data packs."""
    for resource in ['punkt', 'stopwords', 'wordnet']:
        try:
            nltk.data.find(f'tokenizers/{resource}' if resource == 'punkt' else f'corpora/{resource}')
        except LookupError:
            nltk.download(resource, quiet=True)

@st.cache_resource
def load_model():
    """Loads the trained model and artifacts, cached for performance."""
    MODEL_PATH = 'hesitancy_model.pkl'
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file not found at '{MODEL_PATH}'. Please run train_model.py to generate it.")
        st.stop()
    
    model_artifacts = joblib.load(MODEL_PATH)
    return model_artifacts['clf'], model_artifacts['tfidf'], model_artifacts['aspects']

def clean_text(text):
    """Cleans raw text for model prediction (must match training)."""
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\s+', ' ', text)
    text = text.lower().strip()
    tokens = word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(token) for token in tokens if token not in stop_words and len(token) > 2]
    return ' '.join(tokens)
    
# --- App Setup ---

# Download data and load model
download_nltk_data()
clf, tfidf, aspects = load_model()

# --- Streamlit UI ---

st.set_page_config(page_title="Vaccine Hesitancy Detector", layout="centered")

st.title("💉 Vaccine Hesitancy Aspect Detector")
st.write(
    "This tool analyzes text to predict the probability of negative sentiment "
    "across several vaccine-related topics. It uses a model trained on Reddit data."
)

text_input = st.text_area(
    "Enter text to analyze:",
    placeholder="I am worried about the toxins and potential for autism.",
    height=150,
)

if st.button("Analyze Text"):
    if text_input.strip():
        # 1. Clean and vectorize the input text
        cleaned_input = clean_text(text_input)
        vectorized_input = tfidf.transform([cleaned_input])

        # 2. Predict probabilities
        proba_list = clf.predict_proba(vectorized_input)

        # 3. Format the results
        predictions = {aspects[i]: proba_list[i][0, 1] for i in range(len(aspects))}

        # 4. Display results
        st.subheader("Analysis Results")
        st.info(f"**Original Text:** \"{text_input}\"")

        for aspect, prob in predictions.items():
            st.write(f"**{aspect.replace('_', ' ').title()}**")
            st.progress(prob, text=f"{prob:.1%}")

    else:
        st.warning("Please enter some text to analyze.")

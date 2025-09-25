

import streamlit as st
from Bio import Entrez
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# Initialization
# -------------------------------
nltk.download('stopwords')
stop_words = stopwords.words('english')
Entrez.email = "your_email@example.com"  # Required for PubMed API

# -------------------------------
# Functions
# -------------------------------
def search_pubmed(topic, max_results=20):
    handle = Entrez.esearch(db="pubmed", term=topic, retmax=max_results, sort="relevance")
    record = Entrez.read(handle)
    handle.close()
    return record["IdList"]

def fetch_abstract(pmid):
    handle = Entrez.efetch(db="pubmed", id=pmid, rettype="abstract", retmode="text")
    abstract = handle.read()
    handle.close()
    return abstract

def preprocess(text):
    text = text.lower()
    text = ''.join(c for c in text if c.isalpha() or c.isspace())
    tokens = [t for t in text.split() if t not in stop_words]
    return ' '.join(tokens)

def semantic_similarity(abstracts, n_components=5):
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(abstracts)
    lsa = TruncatedSVD(n_components=n_components, random_state=42)
    X_lsa = lsa.fit_transform(X)
    sim_matrix = cosine_similarity(X_lsa)
    return sim_matrix

# -------------------------------
# Streamlit UI
# -------------------------------
st.title("🧠 PubMed Semantic Similarity Explorer")
st.write("Enter a disease or topic below to explore related PubMed research articles by semantic similarity.")

topic = st.text_input("🔍 Enter disease/topic:", "diabetes")
max_results = st.slider("Number of articles to fetch", 10, 100, 20)

if st.button("Search"):
    with st.spinner("Fetching and analyzing abstracts..."):
        pmids = search_pubmed(topic, max_results=max_results)
        abstracts = [fetch_abstract(pmid) for pmid in pmids]
        processed = [preprocess(ab) for ab in abstracts]
        sim_matrix = semantic_similarity(processed)

    st.success(f"✅ Found {len(pmids)} articles related to **{topic}**")

    # Show similarity results
    for idx, pmid in enumerate(pmids):
        st.subheader(f"📄 Article PMID: {pmid}")
        sim_scores = sorted(list(enumerate(sim_matrix[idx])), key=lambda x: x[1], reverse=True)
        st.write("Top related articles:")
        for i, score in sim_scores[1:4]:  # skip itself
            st.write(f"• Related PMID: {pmids[i]} | Similarity: {score:.3f}")

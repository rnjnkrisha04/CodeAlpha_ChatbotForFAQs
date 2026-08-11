import json
import streamlit as st
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download required NLTK resources
nltk.download('punkt', quiet=True)
nltk.download('punkt_tab', quiet=True)
nltk.download('stopwords', quiet=True)

# Page configuration
st.set_page_config(page_title="AI FAQ Chatbot", page_icon="🤖", layout="centered")

st.title("🤖 CodeAlpha FAQ Assistant")
st.caption("Ask questions about the CodeAlpha Internship!")

# Load FAQ dataset
@st.cache_data
def load_faqs():
    with open('faqs.json', 'r', encoding='utf-8') as file:
        return json.load(file)

faqs = load_faqs()
questions = [faq["question"] for faq in faqs]
answers = [faq["answer"] for faq in faqs]

# Preprocessing function using NLTK
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    tokens = word_tokenize(text.lower())
    filtered_tokens = [word for word in tokens if word.isalnum() and word not in stop_words]
    return " ".join(filtered_tokens)

# Prepare TF-IDF vectorizer on preprocessed FAQ questions
processed_questions = [preprocess_text(q) for q in questions]
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(processed_questions)

def get_best_answer(user_query):
    processed_query = preprocess_text(user_query)
    if not processed_query.strip():
        return "I didn't quite catch that. Could you rephrase your question?"
    
    query_vector = vectorizer.transform([processed_query])
    similarity_scores = cosine_similarity(query_vector, tfidf_matrix)
    best_match_idx = similarity_scores.argmax()
    highest_score = similarity_scores[0][best_match_idx]
    
    if highest_score < 0.2:
        return "I'm sorry, I couldn't find a matching answer for your question. Please try rephrasing!"
    
    return answers[best_match_idx]

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Ask me anything about the CodeAlpha Internship."}
    ]

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input from user
if user_prompt := st.chat_input("Type your question here..."):
    # Display user message
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    # Get answer and display response
    bot_response = get_best_answer(user_prompt)
    st.session_state.messages.append({"role": "assistant", "content": bot_response})
    with st.chat_message("assistant"):
        st.markdown(bot_response)
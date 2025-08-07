import streamlit as st
import pandas as pd
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Download NLTK resources (only needed once)
nltk.download('stopwords')
nltk.download('punkt')

# Title
st.title("🎬 IMDB Movie Review Sentiment Classifier")
st.write("Enter a movie review to classify it as **Positive** or **Negative**.")

# Load and preprocess dataset
@st.cache_data
def load_data():
    df = pd.read_csv('IMDB Dataset.csv')
    stop_words = set(stopwords.words('english'))

    def preprocess_text(text):
        text = text.lower()
        text = re.sub(r'<.*?>', '', text)
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        tokens = word_tokenize(text)
        tokens = [word for word in tokens if word not in stop_words]
        return ' '.join(tokens)

    df['cleaned_review'] = df['review'].apply(preprocess_text)
    df['label'] = df['sentiment'].apply(lambda x: 1 if x == 'positive' else 0)
    return df

df = load_data()

# Vectorize
vectorizer = CountVectorizer(binary=True)
X = vectorizer.fit_transform(df['cleaned_review'])
y = df['label']

# Train/test split and model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

# Evaluate model
accuracy = accuracy_score(y_test, model.predict(X_test)) * 100
st.success(f"Model trained with an accuracy of {accuracy:.2f}% on test data.")

# User input
user_review = st.text_area("✍️ Enter your movie review here:")

# Preprocessing function
stop_words = set(stopwords.words('english'))

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)

# Predict
if st.button("Predict Sentiment"):
    if user_review.strip() == "":
        st.warning("Please enter a review first.")
    else:
        cleaned = preprocess_text(user_review)
        vectorized = vectorizer.transform([cleaned])
        prediction = model.predict(vectorized)[0]
        sentiment = "😊 Positive" if prediction == 1 else "😠 Negative"
        st.subheader("Predicted Sentiment:")
        st.info(sentiment)

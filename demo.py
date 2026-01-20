import joblib
import nltk
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import numpy as np
from pyarabic import araby

# Load the saved model and vectorizer
loaded_model = joblib.load('best_classical_ml_model.joblib')
loaded_vectorizer = joblib.load('best_classical_ml_vectorizer.joblib')
def clean_arabic_text(text):
    text = re.sub(r"[^\u0600-\u06FF\s]", "", text) # Regex to keep Arabic letters (Unicode range 0600-06FF) and spaces
    text = re.sub(r'[^\w\s]', '', text) # Remove special characters and symbols
    text = " ".join(text.split()) # Remove extra whitespaces
    return text
def remove_emojis(text):
    emoji_pattern = re.compile(
        "["
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F1E0-\U0001F1FF"  # flags (iOS)
        "\U00002702-\U000027B0"
        "\U000024C2-\U0001F251"
        "]+",
        flags=re.UNICODE,
    )
    return emoji_pattern.sub(r"", text)
def normalize_hamza(text):
  text = text.replace(u"\u0623", u"\u0627")  # Replace Alef with Hamza above to bare Alef
  text = text.replace(u"\u0625", u"\u0627")  # Replace Alef with Hamza below to bare Alef
  text = text.replace(u"\u0624", u"\u0648")  # Replace Waw with Hamza to Waw
  text = text.replace(u"\u0626", u"\u064a")  # Replace Ya with Hamza to Ya
  text = text.replace(u"\u0671", u"\u0627")  # Replace Alef Wasla to bare Alef
  return text
def remove_links(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE) # Remove URLs
    text = re.sub(r'&[a-z]+;', '', text) # Remove HTML entities
    text = re.sub(r"\d+", '', text) # Remove numbers
    return text
def tokenize_tweet(text):
    tokens = word_tokenize(text)
    # Load Arabic stopwords
    stop_words = set(stopwords.words('arabic'))
    # Filter out stopwords
    tokens = [word for word in tokens if word not in stop_words]
    return tokens
def lemmatize_tweet(tokens):
    if hasattr(araby, 'is_stem'):
        # If the token is not already a stem, apply logic (simplistic check here)
        lemmatized_tokens = [token for token in tokens if not araby.is_stem(token)]
    else:
        lemmatized_tokens = tokens
    return lemmatized_tokens
def clean_text(text):
    # Implement any necessary text cleaning steps here
    return
def predict_text(model, vectorizer, text):
    cleaned = clean_text(text)
    vectorized = vectorizer.transform([cleaned])
    return model.predict(vectorized)
while True:
    text = input("Enter text to classify (or 'exit' to quit): ")
    prediction = predict_text(loaded_model, loaded_vectorizer, text)
    print(f"Text: '{text}' -> Prediction: {prediction[0]}")
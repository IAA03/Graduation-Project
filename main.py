# Install dependencies (only once)
# pip install transformers torch arabert

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

# Load AraBERT sentiment model
model_name = "Abdo36/Arabert-Sentiment-Analysis-ArSAS"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

def get_sentiment(text):
    # Tokenize input
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    
    # Predict
    with torch.no_grad():
        outputs = model(**inputs)
        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        label_id = torch.argmax(predictions, dim=1).item()
    
    labels = ["negative", "neutral", "positive"]
    return labels[label_id]

# Example Arabic texts
examples = [
    "هذا الفيلم رائع جداً!",  # "This movie is amazing!"
    "الخدمة سيئة للغاية.",   # "The service is very bad."
]

for text in examples:
    print(f"{text} → {get_sentiment(text)}")

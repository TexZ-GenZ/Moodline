from fastapi import FastAPI
import re 

app = FastAPI()

@app.get("/")
async def greet():
    return {"message": "Hello World"}

""" Constants """
model_path = 'Artifacts/BiGRU.keras'

tokenizer_path = "Artifacts/tokenizer.pkl"

max_sequence_length = 50 

emotion_labels = ['joy', 'sadness', 'anger', 'fear', 'love', 'surprise']

EMOTION_EMOJIS = {
    'joy': '😄',
    'sadness': '😔',
    'anger': '😠',
    'fear': '😨',
    'love': '❤️',
    'surprise': '😲'
}

""" Preprocess the upcoming text """

def preprocess_text(text: str) -> str : 
    text = text.lower()
    text = re.sub(r"'","",text)
    text = re.sub(r"[^a-z0-9]"," ",text)
    text = re.sub(r"\s+"," ",text).strip()
    return text 

""""""
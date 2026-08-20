from fastapi import FastAPI
import re 
from pydantic import BaseModel, Field 
from keras.models import load_model 
from keras.preprocessing.text import Tokenizer
import pickle 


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

"""Request and response Schemas -> Text Input , Prediction Response , Health Response(Server health check)"""

class TextInput(BaseModel):
    text : str = Field(
        ...,
        min_length = 1,
        max_length = 2000,
        description = "Input Text to be predicted",
        json_schema_extra={
            "example" : "I am happy today"
        }
    )

class PredictionResponse(BaseModel):
    text : str = Field(
        ...,
        min_length = 1,
        max_length = 2000,
        description = "Input Text to be predicted",
        json_schema_extra={
            "example" : "I am happy today"
        }
    )

    prediction : str = Field(
        ...,
        min_length = 1,
        max_length = 2000,
        description = "Predicted Emotion",
        json_schema_extra={
            "example" : "joy"
        }
    )

    confidence : float = Field(
        ...,
        min_length = 1,
        max_length = 2000,
        description = "Confidence Score",
        json_schema_extra={
            "example" : 0.9
        }
    )

    all_probabilities : dict = Field(
        ...,
        min_length = 1,
        max_length = 2000,
        description = "Confidence Score",
        json_schema_extra={
            "example" : {
                "joy" : 0.9,
                "sadness" : 0.1,
                "anger" : 0.1,
                "fear" : 0.1,
                "love" : 0.1,
                "surprise" : 0.1
            }
        }
    )

class HealthResponse(BaseModel):
    status : str 
    model_loaded : bool


"""Model Loading and Lifespan Management"""

async def lifespan(app : FastAPI) : 
    print('Loading the model and tokenizer...') 
    load_model(model_path) 
    with open(tokenizer_path ,'rb') as file : 
        tokenizer = pickle.load(file)
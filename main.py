from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from pydantic import BaseModel, Field

from keras.models import load_model
from keras.utils import pad_sequences

import re
import pickle


# ============================================================
# Constants
# ============================================================

model_path = "Artifacts/BiGRU.keras"
tokenizer_path = "Artifacts/tokenizer.pkl"

max_sequence_length = 50

emotion_labels = ["sadness", "joy", "love", "anger", "fear", "surprise"]

EMOTION_EMOJIS = {
    "sadness": "😢",
    "joy": "😄",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲",
}


# ============================================================
# Model storage
# ============================================================

dl_model = {}


# ============================================================
# Text preprocessing
# ============================================================

def preprocess_text(text: str) -> str:
    text = text.lower()

    # Remove apostrophes
    text = re.sub(r"'", "", text)

    # Keep only lowercase letters and numbers
    text = re.sub(r"[^a-z0-9]", " ", text)

    # Replace multiple spaces with a single space
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================
# Request / Response schemas
# ============================================================

class TextInput(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Input text to be predicted",
        json_schema_extra={
            "example": "I am happy today"
        }
    )


class PredictionResponse(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Cleaned input text"
    )

    prediction: str = Field(
        ...,
        min_length=1,
        description="Predicted emotion"
    )

    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence score"
    )

    all_probabilities: dict[str, float] = Field(
        ...,
        description="Probability for every emotion"
    )


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


# ============================================================
# Lifespan
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading the model and tokenizer...")

    try:
        # Load BiGRU model
        dl_model["BiGRU"] = load_model(model_path)

        # Load tokenizer
        with open(tokenizer_path, "rb") as file:
            dl_model["Tokenizer"] = pickle.load(file)

        print("Model and tokenizer loaded successfully!")

    except Exception as e:
        print(f"Error loading model/tokenizer: {e}")

    yield

    print("Unloading the model and tokenizer...")
    dl_model.clear()


# ============================================================
# FastAPI application
# ============================================================

app = FastAPI(
    title="Emotion Classification API",
    description="BiGRU based emotion classification API",
    version="1.0.0",
    lifespan=lifespan
)


# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Static files
# ============================================================

app.mount(
    "/static",
    StaticFiles(directory="static"),
    name="static"
)


# ============================================================
# API Endpoints
# ============================================================

@app.get("/", include_in_schema=False)
async def server_ui():
    return FileResponse("static/index.html")


@app.get("/health", response_model=HealthResponse)
async def health():

    return HealthResponse(
        status="OK",
        model_loaded=(
            dl_model.get("BiGRU") is not None
            and dl_model.get("Tokenizer") is not None
        )
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict(text_input: TextInput):

    # Get model and tokenizer
    BiGRU_model = dl_model.get("BiGRU")
    tokenizer = dl_model.get("Tokenizer")

    # Make sure they are loaded
    if BiGRU_model is None or tokenizer is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not loaded yet"
        )

    # --------------------------------------------------------
    # Preprocess text
    # --------------------------------------------------------

    cleaned_text = preprocess_text(text_input.text)

    # --------------------------------------------------------
    # Tokenize
    # --------------------------------------------------------

    sequence = tokenizer.texts_to_sequences(
        [cleaned_text]
    )

    # --------------------------------------------------------
    # Padding
    # --------------------------------------------------------

    padded_sequence = pad_sequences(
        sequence,
        maxlen=max_sequence_length,
        padding="post",
        truncating="post"
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    prediction = BiGRU_model.predict(
        padded_sequence,
        verbose=0
    )[0]

    # --------------------------------------------------------
    # Get predicted emotion
    # --------------------------------------------------------

    predicted_index = prediction.argmax()

    predicted_emotion = emotion_labels[predicted_index]

    confidence = float(prediction.max())

    # --------------------------------------------------------
    # All probabilities
    # --------------------------------------------------------

    all_probabilities = {
        emotion: float(probability)
        for emotion, probability
        in zip(emotion_labels, prediction)
    }

    # --------------------------------------------------------
    # Return response
    # --------------------------------------------------------

    return PredictionResponse(
        text=cleaned_text,
        prediction=predicted_emotion,
        confidence=confidence,
        all_probabilities=all_probabilities
    )
import os
import string

import joblib
import pandas as pd
import spacy
import torch
import torch.nn as nn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoTokenizer



MODEL_REPO_ID = os.getenv(
    "MODEL_REPO_ID",
    "subho31/ABSAsentiment"
)

TOKENIZER_REPO_ID = os.getenv(
    "TOKENIZER_REPO_ID",
    "subho31/ABSAsentiment"
)

TOKENIZER_SUBFOLDER = "bert_absa_tokenizer"

MODEL_WEIGHTS_FILENAME = "bert_absa_model.pth"
LABEL_ENCODER_FILENAME = "label_encoder.pkl"

HF_TOKEN = os.getenv("HF_TOKEN") or None


BASE_MODEL_REPO_ID = "bert-base-uncased"

MAX_LENGTH = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

app = FastAPI(title="Aspect Based Sentiment Analysis API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)



class BiLstm_net(nn.Module):
    def __init__(self, num_labels: int):
        super().__init__()

        self.bert = AutoModel.from_pretrained(
            BASE_MODEL_REPO_ID,
            token=HF_TOKEN
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(
            self.bert.config.hidden_size,
            num_labels
        )

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }

        # Pass token_type_ids when the tokenizer provides them.
        if token_type_ids is not None:
            model_inputs["token_type_ids"] = token_type_ids

        output = self.bert(**model_inputs)
        cls_vector = output.last_hidden_state[:, 0, :]
        cls_vector = self.dropout(cls_vector)
        logits = self.fc(cls_vector)

        return logits


# -------------------------------------------------------------------
# Load trained model weights, label encoder and tokenizer from Hugging Face.
# These files are cached on the Render server, not on your personal PC.
# -------------------------------------------------------------------
try:
    weights_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=MODEL_WEIGHTS_FILENAME,
        token=HF_TOKEN,
    )

    label_encoder_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=LABEL_ENCODER_FILENAME,
        token=HF_TOKEN,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_REPO_ID,
        subfolder=TOKENIZER_SUBFOLDER,
        token=HF_TOKEN,
    )

    label_le = joblib.load(label_encoder_path)

    model = BiLstm_net(
        num_labels=len(label_le.classes_)
    )

    state_dict = torch.load(
        weights_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

except Exception as exc:
    raise RuntimeError(
        "Failed to load the ABSA artifacts from Hugging Face. "
        "Verify that the repository contains bert_absa_model.pth, "
        "label_encoder.pkl and the bert_absa_tokenizer folder; "
        "also verify repository access and Render environment variables. "
        f"Original error: {exc}"
    ) from exc


# -------------------------------------------------------------------
# Load spaCy English model
# Render build command must install en_core_web_sm.
# -------------------------------------------------------------------
try:
    nlp = spacy.load("en_core_web_sm")
except OSError as exc:
    raise RuntimeError(
        "spaCy model en_core_web_sm is missing. Add "
        "'python -m spacy download en_core_web_sm' "
        "to the Render build command."
    ) from exc


def punc_removal(text: str) -> str:
    text = text.lower()
    return text.translate(
        str.maketrans("", "", string.punctuation)
    )


def aspect(text: str):
    aspects = []
    doc = nlp(text)

    for word in doc:
        if word.pos_ == "NOUN":
            aspects.append(word.text)

    return list(dict.fromkeys(aspects))


# -------------------------------------------------------------------
# Request schemas
# -------------------------------------------------------------------
class ABSA_model(BaseModel):
    sentence: str = Field(
        min_length=1,
        description="Input sentence"
    )


class aspect_choice(BaseModel):
    sentence: str = Field(min_length=1)
    aspects: list[str] = Field(min_length=1)


# -------------------------------------------------------------------
# API endpoints
# -------------------------------------------------------------------
@app.get("/")
def home():
    return {
        "Project": "Aspect Based Sentiment Analysis (ABSA)",
        "Model Used": "BERT Transformer",
        "Device": str(device),
        "Message": (
            "This API extracts possible aspects from a sentence "
            "and predicts sentiment for the selected aspects."
        ),
    }


@app.post("/extract_aspects")
def extract_aspects(data: ABSA_model):
    try:
        extracted_aspects = aspect(data.sentence)

        return {
            "Sentence": data.sentence,
            "Available Aspects": extracted_aspects,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Aspect extraction failed: {str(exc)}",
        )


def create_dataframe(data: aspect_choice):
    sentence = punc_removal(data.sentence)
    available_aspects = aspect(sentence)

    available_aspects_lower = {
        item.casefold() for item in available_aspects
    }

    invalid_aspects = [
        item
        for item in data.aspects
        if item.casefold() not in available_aspects_lower
    ]

    if invalid_aspects:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid aspect(s): {invalid_aspects}",
        )

    return pd.DataFrame({
        "text": [sentence] * len(data.aspects),
        "aspect": data.aspects,
    })


@app.post("/predict")
def predict(data: aspect_choice):
    try:
        df = create_dataframe(data)

        texts = df["text"].astype(str).tolist()
        aspects = df["aspect"].astype(str).tolist()

        encoded = tokenizer(
            texts,
            aspects,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        token_type_ids = encoded.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        with torch.inference_mode():
            logits = model(
                input_ids,
                attention_mask,
                token_type_ids
            )
            predictions = torch.argmax(
                logits,
                dim=1
            ).cpu().numpy()

        df["label"] = label_le.inverse_transform(predictions)

        return df[["text", "aspect", "label"]].to_dict(
            orient="records"
        )

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(exc)}",
        )

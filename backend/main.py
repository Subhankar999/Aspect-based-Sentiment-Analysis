from fastapi import FastAPI , HTTPException , UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import torch 
import torch.nn as nn
import pandas as pd
import numpy as np 
import  joblib
import pickle
import string
import io
import spacy
from transformers import AutoModel , AutoTokenizer
from enum import  Enum
from config import MODEL_PATH

print("Model downloaded at:", MODEL_PATH)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')

app=FastAPI()

app.add_middleware(CORSMiddleware,
allow_origins=["*"],
allow_credentials=False,
allow_methods=["*"],
allow_headers=["*"]
)


# training pipeline

class BiLstm_net(nn.Module):
    def __init__(self,num_labels):
        super().__init__()
        self.bert= AutoModel.from_pretrained("bert-base-uncased")
        self.dropout= nn.Dropout(0.3)
        self.fc=nn.Linear(self.bert.config.hidden_size, num_labels)
        
        
        
    def forward(self,input_ids,attention_mask, token_type_ids):
        output=self.bert(input_ids=input_ids,
                         attention_mask=attention_mask, 
                         token_type_ids=token_type_ids)
        cls_vector=output.last_hidden_state[:,0,:]
        cls_vector=self.dropout(cls_vector)
        logits=self.fc(cls_vector)
         
        
        
        return logits
    
# Model loading
checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=True
)
tokenizer=AutoTokenizer.from_pretrained('bert_absa_tokenizer')
label_le=joblib.load('label_encoder.pkl')
        
model=BiLstm_net(len(label_le.classes_))
state_dict=torch.load(checkpoint,map_location=device)
model.load_state_dict(state_dict)
model=model.to(device)
model.eval()

def punc_removal(text):
    text=text.lower()
    return text.translate(str.maketrans('','',string.punctuation))

def aspect(text): 
    asp=[]
    nlp=spacy.load('en_core_web_sm')

    doc=nlp(text)
    for word in doc:
        if word.pos_ == "NOUN":
            asp.append(word.text)
    
    return list(dict.fromkeys(asp))


# creating thhe BASEMODEL
class ABSA_model(BaseModel):
    sentence :str =Field(min_length=1,description='Text')

class aspect_choice(BaseModel):
    sentence :str
    aspects  :list[str]=Field(min_length=1)

@app.get("/")
def home():
    return{
        'Project':"Aspect Based Sentiment Analysis (ABSA)",
        'Model Used':'BERT Transformer',
        'Message':"""This is an aspect based sentiment analysis model that can choose possible aspects from a given 
                       sentence and predicts sentiments based on those aspects."""
                      
    }
    

@app.post("/extract_aspects")
def extract_aspects(data: ABSA_model):
    try:
        aspects=aspect(data.sentence)
        return{
            'Sentence':data.sentence,
            'Available Aspects':aspects
        }
    except Exception as e:
        
        raise HTTPException(
            status_code=500,
            detail=f'Aspect extraction failed : {str(e)}'
        )


def create_dataframe(data:aspect_choice):
    sentence=data.sentence
    sentence=punc_removal(sentence)
    available_aspects=aspect(sentence)
    
    invalid_aspects=[a for a in data.aspects
                      if a.casefold() not in {x.casefold() for x in available_aspects}]
    
    if invalid_aspects:
        raise HTTPException(
            status_code=400,
            detail=f'Invalid aspect {invalid_aspects}'
        )
    df=pd.DataFrame({
        'text':[sentence] * len(data.aspects),
        'aspect':data.aspects
    })
    return df
    
@app.post("/predict")
def predict(data:aspect_choice):
    try:
        df=create_dataframe(data)
        texts = df["text"].astype(str).tolist()
        aspects = df["aspect"].astype(str).tolist()
        
        inp = tokenizer( texts,aspects,padding=True,truncation=True,max_length=128,return_tensors="pt")
        input_ids = inp["input_ids"].to(device)
        attention_mask = inp["attention_mask"].to(device)
        token_type_ids = inp["token_type_ids"].to(device)
        
        with torch.no_grad():
            output=model.forward(input_ids, attention_mask, token_type_ids)
            predictions=torch.argmax(output, dim=1).cpu().numpy()
        df['label']=label_le.inverse_transform(predictions)
        return df[['text','aspect','label']]
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f'Prediction failed {str(e)}'
        )
    



        

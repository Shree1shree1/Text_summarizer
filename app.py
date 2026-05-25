from fastapi import FastAPI,Request
from pydantic import BaseModel  # python module to validate requests
from transformers import T5ForConditionalGeneration,T5Tokenizer
import torch
import re
from fastapi.templating import Jinja2Templates #UI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles


# Initializing our fastapi App
app = FastAPI(title ="Text Summarizer App", descripion ="Text Summarization using T5",version="1.0")

# Model & Tokenizer
model=T5ForConditionalGeneration.from_pretrained("saved_summary_model")
tokenizer= T5Tokenizer.from_pretrained("saved_summary_model")

# Device

if torch.backends.mps.is_available():
    device =torch.device("mps")
elif torch.cuda.is_available():
    device =torch.device("cuda")
else:
    device =torch.device("cpu")
print("device :",device)
model.to(device)

# Templating
templates =Jinja2Templates(directory=".")

# Input schema for dialogue ==> string

class DialogueInput(BaseModel):
    dialogue: str

def clean_data(text):
    text =re.sub(r"/r/n", " ",text)# lines
    text =re.sub(r"\s+", " ",text) # spaces
    text =re.sub(r"<.*?>"," ",text) # html tags<p> <h1>
    text =text.strip().lower()
    return text

def summarize_dialogue(dialogue: str)->str:
    dialogue =clean_data(dialogue) # clean the data

    #Tokenize
    inputs = tokenizer (
        dialogue,
        padding ="max_length",
        max_length =512,
        truncation =True,
        return_tensors ="pt"
    )

    #Generate the summary ==> Token ids
    model.to(device)
    targets =model.generate(
        input_ids =inputs["input_ids"],
        attention_mask =inputs["attention_mask"],
        max_length =150,
        num_beams =4,  # 4 types of probabilities created
        early_stopping =True
    )

    # Decoded our output
    summary =tokenizer.decode(targets[0],skip_special_tokens =True)  # EOS,SEP
    return summary


# API Endpoints
@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):
    summary = summarize_dialogue(dialogue_input.dialogue)
    return {"summary":summary}

@app.get("/",response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")
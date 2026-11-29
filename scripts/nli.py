from scripts.mau import n_model, n_tokenizer, device
from fastapi import APIRouter
from pydantic import BaseModel
import torch

router = APIRouter() # 8.37 cpu - 1.68 cuda, 84ms ikincide

class Input(BaseModel):
    premise: str
    hypothesis: str

def find_source(retrievals: list, model_answer: str) -> str:
    """ modelin yanıtıyla tüm childları karşılaştır. en ilgili olanın parent_id'sini al. bu id üzerinden source ve headings bilgilerine ulaş """
    
    children = [c.get("text") for c in retrievals]
    _ = ["entailment", "neutral", "contradiction"]
    e_scores = []
    for child in children:
        inputs = n_tokenizer(child, model_answer, truncation=True, return_tensors="pt").to(device)
        with torch.no_grad():
            output = n_model(**inputs)

        probs = torch.softmax(output.logits[0], dim=-1).tolist()
        
        e_scores.append(round(float(probs[0]), 2))
        
    max_e_idx = e_scores.index(max(e_scores))
    
    pid = retrievals[max_e_idx].get("parent_id")
    
    return str(pid)

@router.post("/nli")
def main(body: Input):
    inputs = n_tokenizer(body.premise, body.hypothesis, truncation=True, return_tensors="pt").to(device)
    
    with torch.no_grad():
        output = n_model(**inputs)
    
    probs = torch.softmax(output.logits[0], dim=-1).tolist()
    label_names = ["entailment", "neutral", "contradiction"]
    
    prediction = {name: round(float(p) * 100, 1) for p, name in zip(probs, label_names)}
    
    return prediction

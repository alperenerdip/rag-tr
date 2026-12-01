import torch
from scripts.ml_models import NLIModel

class NLIService():
    def __init__(self, nlim: NLIModel):
        self.device = nlim.device
        self.model = nlim.model
        self.tokenizer = nlim.tokenizer

    def find_source(self, retrievals: list, model_answer: str) -> str:
        children = [c.get("text") for c in retrievals]
        _ = ["entailment", "neutral", "contradiction"]
        
        e_scores = []
        for child in children:
            inputs = self.tokenizer(child, model_answer, truncation=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                output = self.model(**inputs)
            
            probs = torch.softmax(output.logits[0], dim=-1).tolist()
            
            e_scores.append(round(float(probs[0]), 2))
            
        max_e_idx = e_scores.index(max(e_scores))
        
        pid = retrievals[max_e_idx].get("parent_id")
        
        return str(pid)

import torch
from app.ml.models import NLIModel
from app.domain import Child

class NLIService():
    def __init__(self, nlim: NLIModel):
        self.device = nlim.device
        self.model = nlim.model
        self.tokenizer = nlim.tokenizer

    def get_relevant_pid(self, children: list[Child], answer: str) -> str:
        texts = [child.text for child in children]
        _ = ["entailment", "neutral", "contradiction"]
        
        e_scores = []
        for t in texts:
            inputs = self.tokenizer(t, answer, truncation=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                output = self.model(**inputs)
            
            probs = torch.softmax(output.logits[0], dim=-1).tolist()
            
            e_scores.append(round(float(probs[0]), 2))
            
        max_e_idx = e_scores.index(max(e_scores))
        
        parent_id = children[max_e_idx].parent_id
        
        return parent_id

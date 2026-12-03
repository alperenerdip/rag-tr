import torch
from app.ml.models import NLIModel
from app.domain import Parent, Source

class NLIService():
    def __init__(self, nlim: NLIModel):
        self.device = nlim.device
        self.model = nlim.model
        self.tokenizer = nlim.tokenizer

    def get_relevant_source(self, parents: list[Parent], model_answer: str) -> Source:
        texts = [parent.text for parent in parents]
        _ = ["entailment", "neutral", "contradiction"]
        
        e_scores = []
        for t in texts:
            inputs = self.tokenizer(t, model_answer, truncation=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                output = self.model(**inputs)
            
            probs = torch.softmax(output.logits[0], dim=-1).tolist()
            
            e_scores.append(round(float(probs[0]), 2))
            
        max_e_idx = e_scores.index(max(e_scores))
        
        parent = parents[max_e_idx]
        source = Source(parent.source, parent.headings)
        
        return source

import torch
import logging
from app.domain import Child
from app.ml.models import NLIModel
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

class NLIService():
    def __init__(self, nlim: NLIModel):
        self.device = nlim.device
        self.model = nlim.model
        self.tokenizer = nlim.tokenizer

    def get_relevant_pid(self, children: list[Child], answer: str) -> str | None:
        THRESHOLD = 0.6
        texts = [child.text for child in children]
        _ = ["entailment", "neutral", "contradiction"]

        e_scores = []
        for t in texts:
            inputs = self.tokenizer(t, answer, truncation=True, return_tensors="pt").to(self.device)
            with torch.no_grad():
                output = self.model(**inputs)

            probs = torch.softmax(output.logits[0], dim=-1).tolist()

            e_scores.append(round(float(probs[0]), 2))

        logger.info("Entailment scores: %s", e_scores)

        max_e = max(e_scores)
        logger.info("Max entailment score: %.2f", max_e)
        if max_e < THRESHOLD:
            return None

        max_e_idx = e_scores.index(max_e)
        parent_id = children[max_e_idx].parent_id
        logger.info("Parent id: %s", parent_id)
        return parent_id

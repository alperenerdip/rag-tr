import os
from tqdm import tqdm
from app.domain import Child
from datetime import datetime
from app.config import Settings
from dataclasses import dataclass
from app.ml.models import build_models
from qdrant_client import QdrantClient
from app.services.retrieval import Retriever
from evaluation.datasets.test_data import test_X, test_y, test_A, test_b

TEST = False

X_data = test_A if TEST else test_X
y_data = test_b if TEST else test_y

@dataclass
class Result:
    retrievals: list[Child]
    correct_pids: tuple

@dataclass
class Metrics:
    k: int
    recall: float
    hit_rate: float
    mrr: float

@dataclass
class AvgMetrics:
    avg_duration: float
    avg_k: float
    avg_recall: float
    avg_hit_rate: float
    avg_mrr: float
    
def validate():
    assert len(X_data) == len(y_data), f"Uzunluk farkı: X={len(X_data)}, y={len(y_data)}"
    for i, y in enumerate(y_data):
        assert isinstance(y, (tuple, list)), f"{i}. cevap tuple değil (virgül eksik?): {y!r}"
        assert len(y) > 0, f"{i}. cevap boş"
    seen = {}
    for i, q in enumerate(X_data):
        if q in seen:
            print(f"UYARI: Tekrar eden soru ({seen[q]} ve {i}): {q}")
        seen[q] = i

def metrics(retriever: Retriever):    
    n = len(X_data)
    for X, y in tqdm(zip(X_data, y_data), total=n):
        try:
            retrievals = retriever.retrieve(prompt=X)
            out = Result(retrievals, y)
            yield out
            
        except Exception:
            continue

def calc(result: Result):
    p_ids = dict.fromkeys([child.parent_id.strip() for child in result.retrievals])
    gold = result.correct_pids
    mrr = 0
    for rank, pid in enumerate(p_ids, start=1):
        if pid in gold:
            mrr = 1 / rank
            break
        
    k = len(p_ids)
    correct = len(p_ids.keys() & gold)
    hit_rate = 1 if correct > 0 else 0
    recall = correct / len(gold)
    
    return Metrics(k, recall, hit_rate, mrr)

def merge_results(metrics: list[Metrics], n: int, total_duration):
    total_k = total_recall = total_hit_rate = total_mrr = 0
    
    for m in metrics:
        total_k += m.k
        total_recall += m.recall
        total_hit_rate += m.hit_rate
        total_mrr += m.mrr
    
    avg_duration = total_duration / n
    avg_k = round(total_k / n, 2)
    avg_recall = round((total_recall / n)*100, 2)
    avg_hit_rate = round((total_hit_rate / n)*100, 2)
    avg_mrr = round(total_mrr / n, 2)

    return AvgMetrics(avg_duration, avg_k, avg_recall, avg_hit_rate, avg_mrr)

def save_results(config: Settings, a: AvgMetrics, n: int):
    os.makedirs("evaluation/results", exist_ok=True)
    with open("evaluation/results/test_results.txt", "a", encoding="utf-8") as f:
        f.write(f"============================== EVALUATION RESULTS - {n} ÖRNEK ==============================\n")
        f.write(f"Average Duration: {a.avg_duration:.4f}s\n")
        f.write(f"Average Parent k: {a.avg_k}\n")
        f.write(f"Recall: %{a.avg_recall}\n")
        f.write(f"Hit Rate: %{a.avg_hit_rate}\n")
        f.write(f"MRR: {a.avg_mrr}\n")
        f.write("\n")
        f.write("######## CURRENT CONFIG ########\n")
        f.write(f"Embed Dim: {config.embed_dim}\n")
        f.write(f"Dense Model: {config.dense_model_id}\n")
        f.write(f"Sparse Model: {config.sparse_model_id}\n")
        f.write(f"Reranker Model: {config.reranker_model_id}\n")
        f.write(f"Dense Limit: {config.dense_limit}\n")
        f.write(f"Sparse Limit: {config.sparse_limit}\n")
        f.write(f"Query Limit: {config.query_limit}\n")
        f.write(f"Return Limit (child k): {config.return_limit}\n")
        f.write(f"Parent Max Tokens: {config.parent_max_tokens}\n")
        f.write(f"Child Max Tokens: {config.child_max_tokens}\n")
        f.write("\n")

def main():
    validate()
    start = datetime.now()
    try:
        config = Settings()
        q_client = QdrantClient(url=config.q_url)
    except Exception:
        raise RuntimeError("bağlantı kurulamadı")
    
    try:
        metrics_list = []
        i = 0
        retriever = Retriever(config=config, models=build_models(config), q_client=q_client)
        metr = metrics(retriever)
        for m in metr:
            i += 1
            metrics_list.append(calc(m))
        
        total_duration = datetime.now() - start
        merged_results = merge_results(metrics_list, i, total_duration.total_seconds())
        save_results(config, merged_results, i)
        
    except Exception as e:
        raise RuntimeError(repr(e))    
    
    finally:
        q_client.close()
        
if __name__ == "__main__":
    main()
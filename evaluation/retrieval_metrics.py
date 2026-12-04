import os
from tqdm import tqdm
from qdrant_client import QdrantClient
from app.services.retrieval import Retriever
from app.ml.models import build_models
from app.config import Settings
from evaluation.datasets.test_data import test_X, test_y, test_A, test_b

TEST = True

X_data = test_A if TEST else test_X
y_data = test_b if TEST else test_y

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
    validate()
    
    n = len(X_data)
    total_k = recalls = hits = mrr = 0
    errors = []

    for i, (X, y) in tqdm(enumerate(zip(X_data, y_data)), total=n):
        gold = {str(g).strip() for g in y}
        try:
            retrievals = retriever.retrieve(prompt=X)
        except Exception as e:
            errors.append({"i": i, "soru": X, "hata": repr(e)})
            continue

        p_ids = dict.fromkeys([child.parent_id.strip() for child in retrievals])
        
        for rank, pid in enumerate(p_ids, start=1):
            if pid in gold:
                mrr += 1 / rank
                break
        
        total_k += len(p_ids)
        corrects = len(p_ids.keys() & gold)
        
        hits += 1 if corrects > 0 else 0
        
        recall = corrects / len(gold)
        recalls += recall

    ok = n - len(errors)
    if ok == 0:
        raise RuntimeError("Hiçbir sorgu başarılı olmadı.")
    
    avg_k = round(total_k / ok, 2)
    avg_recall = round(recalls / ok, 4)
    avg_hit_rate = round(hits / ok, 4)
    avg_mrr = round(mrr / ok, 4)
    
    config = retriever.get_config()
    
    os.makedirs("evaluation/results", exist_ok=True)
    with open("evaluation/results/test_results.txt", "a", encoding="utf-8") as f:
        f.write(f"============================== EVALUATION RESULTS - {ok}/{n} ÖRNEK ==============================\n")
        f.write(f"Average Parent k: {avg_k}\n")
        f.write(f"Recall: %{round(avg_recall*100, 2)}\n")
        f.write(f"Hit Rate: %{round(avg_hit_rate*100, 2)}\n")
        f.write(f"MRR: {round(avg_mrr, 2)}\n")
        f.write("\n")
        f.write("######## CURRENT CONFIG ########\n")
        f.write(f"Embed Dim: {config.embed_dim}\n")
        f.write(f"Dense Model: {config.dense_id}\n")
        f.write(f"Sparse Model: {config.sparse_id}\n")
        f.write(f"Reranker Model: {config.reranker_id}\n")
        f.write(f"Dense Limit: {config.dense_limit}\n")
        f.write(f"Sparse Limit: {config.sparse_limit}\n")
        f.write(f"Query Limit: {config.query_limit}\n")
        f.write(f"Return Limit (child k): {config.return_limit}\n")
        f.write(f"Parent Max Tokens: {config.parent_max_tokens}\n")
        f.write(f"Child Max Tokens: {config.child_max_tokens}\n")
        f.write("\n")


def main():
    config = Settings()
    q_client = QdrantClient(url=config.q_url)
    try:
        retriever = Retriever(config=config, models=build_models(config), q_client=q_client)
        metrics(retriever)
    finally:
        q_client.close()
        
if __name__ == "__main__":
    main()
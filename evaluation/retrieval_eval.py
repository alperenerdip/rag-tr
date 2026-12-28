import os
import re
import json
from tqdm import tqdm
from app.domain import Chunk
from datetime import datetime
from app.config import Settings
from dataclasses import dataclass
from app.ml.models import build_models
from qdrant_client import QdrantClient
from app.services.retrieval import Retriever

@dataclass
class Result:
    retrievals: list[Chunk]
    data: dict

@dataclass
class Metrics:
    hit_rate: float
    mrr: float

@dataclass
class AvgMetrics:
    avg_duration: float
    avg_hit_rate: float
    avg_mrr: float

def get_retrieves(retriever: Retriever, ds_path) -> list[Result]:
    with open(ds_path, "r", encoding="utf-8") as f:
        count = sum(1 for _ in f)
        
    with open(ds_path, "r", encoding="utf-8") as f:
        result_list = []
        for r in tqdm(f, total=count, desc="Evaluation"):
            row = json.loads(r)
            X = row["prompt"]
            retrieves = retriever.retrieve(X)
            result = Result(retrieves, row)
            result_list.append(result)
            
        return result_list

def save_log(results: list[Result]) -> None:
    l = []
    for result in results:
        texts = {i: c.text for i, c in enumerate(result.retrievals)}
        result.data.update(texts)
        l.append(result.data)
    
    if l:
        with open("evaluation/results/retrieval_eval_logs.jsonl", "a", encoding="utf-8") as f:
            json.dump(l, f, ensure_ascii=False, indent=2)
            
        
def calc(results: list[Result]) -> tuple[list[Metrics], list[Result]]:
    mrr = hit_rate = 0
    not_found_list = []
    found_list = []
    for result in results:
        texts = [c.text for c in result.retrievals]
        y = result.data["relevant_sentence"]
        clean_y = re.sub(r'\\"|"|\'', "", y)
        for rank, t in enumerate(texts, start=1):
            found = False
            clean_t = re.sub(r'\\"|"|\'', "", t)
            if clean_y in clean_t:
                found = True
                hit_rate = 1
                mrr = 1 / rank
                found_list.append(Metrics(hit_rate, mrr))
                break
            
        if not found:
            not_found_list.append(result)
                
                
    return found_list, not_found_list

def merge_results(metrics: list[Metrics], n: int, total_duration):
    total_hit_rate = total_mrr = 0

    for m in metrics:
        total_hit_rate += m.hit_rate
        total_mrr += m.mrr

    avg_duration = total_duration / n
    avg_hit_rate = round((total_hit_rate / n)*100, 2)
    avg_mrr = round(total_mrr / n, 2)

    return AvgMetrics(avg_duration, avg_hit_rate, avg_mrr)

def save_results(config: Settings, a: AvgMetrics, n: int):
    os.makedirs("evaluation/results", exist_ok=True)
    with open("evaluation/results/retrieval_results.txt", "a", encoding="utf-8") as f:
        f.write(f"============================== EVALUATION RESULTS - {n} ÖRNEK ==============================\n")
        f.write(f"Average Duration: {a.avg_duration:.4f}s\n")
        f.write(f"Hit Rate@{config.return_limit}: %{a.avg_hit_rate}\n")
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
        f.write(f"k: {config.return_limit}\n")
        f.write("\n")

def main():
    try:
        config = Settings()
        q_client = QdrantClient(url=config.q_url)
        retriever = Retriever(config=config, models=build_models(config), q_client=q_client)
        
    except Exception:
        raise RuntimeError("bağlantı kurulamadı")

    try:
        start = datetime.now()
        ds_path = f"{config.dataset_dir}/ai_dataset.jsonl"
        result_list = get_retrieves(retriever, ds_path)
        metric_list, not_found_list = calc(result_list)
        n = len(metric_list) + len(not_found_list)
        total_duration = datetime.now() - start
        merged_results = merge_results(metric_list, n, total_duration.total_seconds())
        save_results(config, merged_results, n)
        save_log(not_found_list)
        
    except Exception as e:
        raise RuntimeError(repr(e))

    finally:
        q_client.close()

if __name__ == "__main__":
    main()

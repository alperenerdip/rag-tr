import os
from evaluation.datasets.test_data import test_X, test_y
from tqdm import tqdm
from app.api.deps import get_retriever
from app.api.routes.retrieval import Query

def validate(X_data, y_data):
    assert len(X_data) == len(y_data), f"Uzunluk farkı: X={len(X_data)}, y={len(y_data)}"
    for i, y in enumerate(y_data):
        assert isinstance(y, (tuple, list)), f"{i}. cevap tuple değil (virgül eksik?): {y!r}"
        assert len(y) > 0, f"{i}. cevap boş"
    seen = {}
    for i, q in enumerate(X_data):
        if q in seen:
            print(f"UYARI: Tekrar eden soru ({seen[q]} ve {i}): {q}")
        seen[q] = i

def metrics(X_data: list, y_data: list):
    retriever = get_retriever()

    validate(X_data, y_data)
    n = len(X_data)
    total_k = recalls = precisions = f1s = 0
    errors = []

    for i, (X, y) in tqdm(enumerate(zip(X_data, y_data)), total=n):
        gold = {str(g).strip() for g in y}
        try:
            retrievals = retriever.retrieve(Query(prompt=X))
        except Exception as e:
            errors.append({"i": i, "soru": X, "hata": repr(e)})
            continue

        p_ids = {str(d.get("parent_id")).strip() for d in retrievals if d.get("parent_id")}
        total_k += len(p_ids)
        corrects = len(p_ids & gold)

        recall = corrects / len(gold)
        precision = corrects / len(p_ids) if p_ids else 0.0
        f1 = 2 * recall * precision / (recall + precision) if (recall + precision) else 0.0

        recalls += recall
        precisions += precision
        f1s += f1

    ok = n - len(errors)
    if ok == 0:
        raise RuntimeError("Hiçbir sorgu başarılı olmadı.")
    avg_k = round(total_k / ok, 2)

    os.makedirs("tests", exist_ok=True)
    with open("tests/test_results.txt", "a", encoding="utf-8") as f:
        f.write(f"========== TEST RESULTS (query-passage prefixleri eklendi) - {ok}/{n} ÖRNEK ==========\n")
        f.write(f"Ortalama k (tekil parent): {avg_k}\n")
        f.write(f"Recall: %{round(recalls / ok * 100, 2)}\n")
        f.write(f"Precision: %{round(precisions / ok * 100, 2)}\n")
        f.write(f"F1 (macro): %{round(f1s / ok * 100, 2)}\n")
        f.write("\n")
        
if __name__ == "__main__":
    metrics(test_X, test_y)
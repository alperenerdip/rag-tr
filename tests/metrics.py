from datas.test_data import test_X, test_y
from scripts.retrieval import retrieve, Query

# recall = doğru getirilen / getirmesi gereken
# precision = doğru getirilen / k
    
def metrics(X_data: list, y_data: list):
    data_len = len(X_data)
    total_k = 0
    recalls = 0
    precisions = 0
    f1s = 0
    for X, y in list(zip(X_data, y_data)):
        y_len = len(y)
        corrects = 0
        text = Query(prompt=X)
        retrievals = retrieve(text)
        p_ids = set([d.get("parent_id") for d in retrievals])
        total_k += len(p_ids)
        
        for id in p_ids:
            if id in y:
                corrects += 1
                        
        recall = corrects / y_len
        precision = corrects / len(p_ids)
        f1 = (2*((recall*precision) / (recall+precision)))
        
        recalls += recall
        precisions += precision
        f1s += f1
    
    aavg_k = total_k / data_len
    avg_k = round(aavg_k, 2)
    
    total_recall = recalls / data_len
    total_precision = precisions / data_len
    total_f1 = f1s / data_len
        
    with open("tests/test_results.txt", "a", encoding="utf-8") as f:
        f.write(f"========== TEST RESULTS (parent-child ilk test) - TOPLAM {data_len} ÖRNEK ==========\n")
        f.write(f"Recall@{avg_k}: %{round(total_recall*100, 2)}\nPrecision@{avg_k}: %{round(total_precision*100, 2)}\nF1@{avg_k}: %{round(total_f1*100, 2)}\n\n")
    
if __name__ == "__main__":
    metrics(test_X, test_y)
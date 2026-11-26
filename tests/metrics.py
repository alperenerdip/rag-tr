import datas.test_data as test_data
from scripts.retrieval import retrieve, Query

X_data = test_data.gozlukculuk_X + test_data.organ_nakli_X + test_data.radyoloji_X
y_data = test_data.gozlukculuk_y + test_data.organ_nakli_y + test_data.radyoloji_y
k = 3

# recall = doğru getirilen / getirmesi gereken
# precision = doğru getirilen / k
    
def get_data(X_data: list, y_data: list):
    corrects = []
    total_y = 0
    for X, y in list(zip(X_data, y_data)):
        total_y += len(y)
        text = Query(prompt=X[0])
        retrievals = retrieve(text)
        chunk_nos = [c.get("chunk_no") for c in retrievals]
        for no in chunk_nos:
            if no in y:
                corrects.append(no)
                
    return corrects, total_y, len(y_data)

def metrics():
    corrects, total_y, data_len = get_data(X_data, y_data)
    
    recall = len(corrects) / total_y
    precision = len(corrects) / (k*data_len)
    f1 = (2*((recall*precision) / (recall+precision)))
    
    with open("tests/test_results.txt", "w", encoding="utf-8") as f:
        f.write(f"========== TEST RESULTS - TOPLAM {data_len} ÖRNEK ==========\n")
        f.write(f"Recall@{k}: %{round(recall*100, 2)}\nPrecision@{k}: %{round(precision*100, 2)}\nF1: %{round(f1*100, 2)}")
        
if __name__ == "__main__":
    metrics()
# rag-tr

Türkçe dokümanlar üzerinde soru-cevap yapan bir RAG (Retrieval-Augmented Generation) servisi.

## Özellikler

| Özellik | Açıklama | Kullanılan araç |
|---|---|---|
| Doküman işleme | PDF, DOCX, PPTX ve XLSX dosyalarını parçalara ayırıp indeksler | Docling |
| Hibrit arama | Dense ve sparse vektörlerle arama, RRF ile birleştirme | Qdrant, FastEmbed |
| Reranking | Bulunan parçaları sorguya göre yeniden sıralar | Jina Reranker |
| Kaynak tespiti (NLI) | Natural Language Inference ile yanıtı en güçlü destekleyen (entailment) parçayı bulur ve kaynak dosya ile başlığı gösterir | mDeBERTa (MNLI/XNLI) |
| Streaming | Yanıtı SSE ile parça parça iletir | FastAPI |
| Oturum ve limitler | Sohbet geçmişi, token limiti ve rate limit | Redis |
| Tracing | LLM çağrılarını izler | Phoenix |

## Kurulum

1. Bağımlılıkları yükleyin:

   ```bash
   pip install -r requirements.txt
   ```

2. Proje dizininde bir `.env` dosyası oluşturun:

   ```env
   OPENAI_API_KEY=...
   COLLECTION_NAME=...
   LOG_DIR=logs
   Q_PORT=6333
   R_PORT=6379
   P_PORT=6006
   ```

3. Qdrant, Redis ve Phoenix'i başlatın:

   ```bash
   docker compose up -d
   ```

4. API'yi çalıştırın:

   ```bash
   uvicorn app.main:app --port 8989
   ```

## Endpoint'ler

| Endpoint | Açıklama |
|---|---|
| `POST /ingest` | Dosya yükler ve indeksler |
| `POST /retrieve` | Sorguya en uygun parçaları döndürür |
| `POST /chat` | Sohbet yanıtını SSE ile akıtır |

## CLI ile sohbet

```bash
python -m cli.chat_client
```


![CLI sohbet ekranı](assets/cli-test.png)

## Evaluation

Retrieval kalitesi 396 soruluk etiketli bir veri seti üzerinde ölçüldü. Her soru için doğru `parent_id`'ler bellidir.

| Deney | Avg. k | Recall | Precision | F1 |
|---|---|---|---|---|
| Parent-child | 2.64 | %94.95 | %40.82 | %55.77 |
| + Query-passage prefixleri | 2.63 | %95.03 | %40.82 | %55.82 |

> Soru seti Claude Sonnet 5.5 modeli ile hazırlandı. Yalnızca retrieval ölçülür, LLM yanıtı ve NLI kaynak tespiti bu değerlendirmeye dahil değildir.

Evaluation aşamasında kullanılan belgeler:

- [Anayasa Mahkemesi İçtüzüğü](https://www.mevzuat.gov.tr/MevzuatMetin/17.5.1.pdf)
- [Organ Nakli Hizmetleri Yönetmeliği](https://www.mevzuat.gov.tr/MevzuatMetin/yonetmelik/7.5.39872.pdf)
- [Sağlık Hizmetleri Temel Kanunu](https://www.mevzuat.gov.tr/MevzuatMetin/1.5.3359.pdf)

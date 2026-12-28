# rag-tr

Türkçe dokümanlar üzerinde soru-cevap yapan ve yanıtın kaynağını gösteren bir RAG servisi.

## Özellikler

| Özellik | Açıklama | Kullanılan araç |
|---|---|---|
| Doküman işleme | PDF, DOCX, PPTX ve XLSX dosyalarını chunk'lara ayırıp indeksler | Docling |
| Hibrit arama | Dense ve sparse vektörlerle arama, RRF ile birleştirme | Qdrant, FastEmbed |
| Reranking | Bulunan chunk'ları sorguya göre yeniden sıralar | Jina Reranker |
| Yanıt üretimi | Model, gerektiğinde `retrieve` tool'unu çağırarak yanıt verir | OpenAI Responses API |
| Kaynak gösterimi | Modelin yaptığı alıntıyı chunk'larla eşleştirip dosya ve başlığı bulur | RapidFuzz |
| Streaming | Yanıtı SSE ile token token iletir | FastAPI |
| Oturum ve limitler | Sohbet geçmişi, token limiti ve rate limit | Redis |

## Kurulum

Gerekenler: Python 3.13+, [uv](https://docs.astral.sh/uv/) ve Docker.

1. Bağımlılıkları yükleyin:

   ```bash
   uv sync
   ```

2. Proje dizininde bir `.env` dosyası oluşturun:

   ```env
   OPENAI_API_KEY=...
   COLLECTION_NAME=rag-tr
   LOG_DIR=logs
   CHUNK_DIR=chunks
   DATASET_DIR=evaluation/datasets
   SAVE_CHUNKS=false
   Q_PORT=6333
   R_PORT=6379
   ```

   Portları değiştirirseniz `Q_URL` ve `R_URL` değerlerini de ekleyin. Diğer ayarlar `app/config.py` içindedir.

3. Qdrant ve Redis'i başlatın:

   ```bash
   docker compose up -d
   ```

4. API'yi çalıştırın:

   ```bash
   uv run uvicorn app.main:app --port 8989
   ```

## Endpoint'ler

| Endpoint | Açıklama |
|---|---|
| `POST /ingest` | Dosyaları yükler ve indeksler |
| `POST /retrieve` | Sorguya en uygun chunk'ları döndürür |
| `POST /chat` | Streaming ile sohbet |

## CLI

API çalışırken terminalden sohbet etmek için:

```bash
uv run python -m cli.chat_client
```

![CLI sohbet ekranı](assets/cli-test.png)

## Testler

```bash
uv run python -m pytest tests
```

Testler OpenAI, Qdrant veya Redis gerektirmez. `main` branch'ine açılan her pull request'te GitHub Actions ile otomatik çalışır.

## Tasarım kararları

### Kaynak gösterimi

Üç strateji sırayla denendi:

1. **Sadece LLM:** Modelden yanıtla birlikte kaynağı da söylemesi istendi. Söylediği kaynağın doğruluğu garanti edilemediği için başka çözümler arandı.
2. **NLI (Natural Language Inference):** Yanıt ve chunk'lar bir NLI modeline verildi, yanıtı en güçlü destekleyen chunk kaynak olarak gösterildi. Ek bir model bağımlılığı getirdiği, gecikmeyi artırdığı ve isabet oranı düşük kaldığı için vazgeçildi ([sonuçlar](#evaluation)).
3. **LLM + alıntı eşleştirme (kullanılan):** Yanıtı zaten bir LLM ürettiği için, ayrı bir model eklemek yerine kaynak bilgisi de ondan alındı. Model, yanıtını destekleyen cümleleri chunk'lardan birebir kopyalayarak `quotes` alanında verir. Bu alıntılar önce exact match, bulunamazsa fuzzy match ile chunk'larda aranır. Eşleşen chunk'ın dosyası ve başlığı kullanıcıya gösterilir, eşleşme yoksa kaynak gösterilmez.

Böylece ilk stratejideki güven sorunu da çözülür: modelin verdiği alıntı, kaynak olarak gösterilmeden önce kodla doğrulanır.

### Parent-child chunking

Projenin ilerleyen aşamalarında denendi, ancak kullanılan veri setine uygun olmadığı gözlemlendi ve kaldırıldı. Uzun bölümlere sahip büyük belgelerde faydalı olabilir, bu veri setinde ise gereksiz karmaşıklık getiriyordu.

## Evaluation

Kaynak gösterimi için denenen yöntemler, cevabı dokümanda bulunan 38 soru üzerinde ölçüldü:

| Yöntem | Doğru kaynak |
|---|---|
| NLI | %73,7 (28/38) |
| RRF | %92,1 (35/38) |
| Reranker | %94,7 (36/38) |
| **Alıntı eşleştirme** (kullanılan) | **%100 (38/38)** |

Alıntı eşleştirme koşusunda cevabı dokümanda bulunmayan 18 sorunun 17'sinde model bunu doğru şekilde belirtti ve hiçbirinde kaynak göstermedi.

> Veri seti küçük olduğu için sonuçlar genel başarıyı değil, yöntemler arasındaki farkı gösterir. Ayrıntılar `evaluation/results` klasöründedir.

Evaluation'ı çalıştırmak OpenAI API kullanır ve ücretlidir:

```bash
uv run python -m evaluation.eval --limit 5
```

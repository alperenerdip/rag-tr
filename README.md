# rag-tr

**rag-tr**, yüklediğiniz belgeler üzerinden Türkçe soru-cevap yapabilen, genel amaçlı bir belge sohbet sistemidir.

## Özellikler

- **Parent-child stratejisi:** Belgeler önce büyük bağlam parçalarına (parent), ardından aramada kullanılan küçük parçalara (child) bölünür. Arama küçük parçalar üzerinde yapılır modele ise bu parçaların ait olduğu büyük parçalar verilir. Böylece hem isabetli arama hem de zengin bağlam elde edilir.
- **Hybrid Search:** Dense ve Sparse vektörleri üzerinden yapılan aramalar RRF ile birleştirilir.
- **Reranking:** Bulunan sonuçlar çok dilli bir cross-encoder modeliyle yeniden sıralanır.
- **Query Routing:** Kullanıcının mesajını olduğu gibi retrieval yapmak istemeyiz çünkü çoğu mesaj aynı anlamda değildir. Bu sebeple retrieval yapmadan önce mesajın `niyetini` anlamamız gerekir. Bu projede niyet türleri 3 kategoriye ayrıldı:
1. `new_topic`: Yeni konu başlangıcı. Kullanıcı, daha önceki sorularından bağımsız konuda bir soru sorarsa bu türdedir.
2. `casual`: Retrieval gerektirmeyen, LLM ile yapılan sohbet. Örneğin: `Teşekkürler`, `Tekrar anlatır mısın?`
3. `followup`: Ayırt edilmesi en önemli olan kategori. Kullanıcının: `peki bunun fiyatı nedir?` sorusunu olduğu gibi retrieval yaparsak elimiz boş döneriz. Tabiiki LLM bağlamdan bunun önceki konuyla ilgili olduğunu bilip tool calling yaparak doğru chunkların gelmesini sağlayacaktır fakat bu daha fazla maliyete ve kullanıcının daha uzun beklemesine yol açar. Bu yüzden LLM'e retrieval tool fonksiyonu bağlıyoruz ama çok da kullanmasın istiyoruz.
- **Retrieval Logic:** Kullanıcı mesajı, ilk olarak yukarıdaki 3 kategoriye göre sınıflandırılır. Eğer `new_topic` ise olduğu gibi retrieval'a gönderilir, `casual` ise retrieve olmaz, kullanıcı mesajı direkt LLM'e gider, `followup` ise redis üzerinden geçmiş prompt ve türleri okunur. Ardından listenin en sonundaki (yani en yakın tarihli) `new_topic` kategorili mesaj alınır ve kullanıcı mesajının önüne yerleştirip o şekilde retrieval yapılır. Örnek:

  | Sıra | Kullanıcı mesajı | Kategori |
  |---|---|---|
  | İlk soru | Dizi ile Dizi listesi arasındaki farklar nelerdir? | `new_topic` |
  | İkinci soru | Sıralama algoritmaları hakkında bahset | `new_topic` |
  | Üçüncü soru | hangisi daha verimlidir? | `followup` |

  Son soru `followup` kategorisinde olduğu için en yakın geçmişteki `new_topic` mesajı ile birleştirilir ve bu şekilde görünür: `Sıralama algoritmaları hakkında bahset hangisi daha verimlidir?` Bu şekilde retrieval yaptığımız için istediğimiz sonuçlar gelir ve LLM'in tool kullanmasına ihtiyaç kalmadan yanıt verilir.
- **Inference & Streaming:** Terminal üzerinden streaming özelliği ile inference yapılır. Streaming için: `httpx-sse`, markdown dönüşümü, estetik görünüm ve kullanıcı deneyimi için `rich` kütüphanesi kullanıldı.

## Kullanılan Teknolojiler

| Bileşen | Teknoloji |
|---|---|
| API | FastAPI, Uvicorn |
| Vektör veritabanı | Qdrant |
| Önbellek / oturum | Redis |
| Belge işleme | Docling, semchunk |
| Dense embedding | `intfloat/multilingual-e5-small` |
| Sparse embedding | `Qdrant/bm25` |
| Reranker | `jinaai/jina-reranker-v2-base-multilingual` |
| Dil modeli | OpenAI API |

Embedding ve reranker modelleri hızlı ve hafif olduğu için [FastEmbed](https://github.com/qdrant/fastembed) üzerinden çalıştırılır.

## Kurulum

### 1. Depoyu klonlayın ve sanal ortam oluşturun

```bash
git clone https://github.com/alperenerdip/rag-tr.git
cd rag-tr
python -m venv .venv
```

Sanal ortamı etkinleştirin:

```bash
# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate
```

### 2. Bağımlılıkları yükleyin

```bash
pip install -r requirements.txt
```

### 3. Ortam değişkenlerini tanımlayın

Proje kök dizininde bir `.env` dosyası oluşturun ve aşağıdaki değişkenleri tanımlayın:

| Değişken | Açıklama |
|---|---|
| `OPENAI_API_KEY` | OpenAI API anahtarınız |
| `URL` | Qdrant bağlantı adresi (ör. `http://localhost:6333`) |
| `Q_PORT` | Qdrant'ın dışarıya açılacağı port |
| `R_PORT` | Redis'in dışarıya açılacağı port |
| `PC_COLLECTION_NAME` | Belge parçalarının tutulacağı Qdrant koleksiyonunun adı |
| `QRW_COL_NAME` | Intent sınıflandırma örneklerinin tutulacağı Qdrant koleksiyonunun adı |

### 4. Qdrant ve Redis'i başlatın

```bash
docker compose up -d
```

> Veriler `qdrant_data/` ve `redis_data/` klasörlerinde kalıcı olarak saklanır.

### 5. API'yi başlatın

Proje kök dizininden çalıştırın:

```bash
uvicorn scripts.main:app --port 8989
```

API dokümantasyonuna (Swagger UI) `http://localhost:8989/docs` adresinden ulaşabilirsiniz.

> NOT: Swagger UI çoklu dosya upload işleminde hata verebiliyor. Ingest yapacağınız zaman Postman veya curl kullanmanız daha iyi olur.
## Kullanım

### Belge yükleme — `POST /pc-ingest`

```bash
curl -X POST http://localhost:8989/pc-ingest \
  -F "files=@belge.pdf" \
  -F "page_level=false"
```

Oluşturulan chunklar incelenebilmesi için `scripts/chunks/` klasörüne `<dosya-adı>-P.txt` (parent) ve `<dosya-adı>-C.txt` (child) olarak da yazılır.

### Arama — `POST /retrieve`

Yalnızca arama yapar, dil modelini çağırmaz. Arama kalitesini test etmek için kullanışlıdır.

```bash
curl -X POST http://localhost:8989/retrieve \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Komisyon kararlarına itiraz süresi nedir?"}'
```

### Sohbet — `POST /rag`

Soruyu yanıtlar ve sonucu SSE ile akış halinde döndürür.

```json
{
  "query": { "prompt": "Komisyon kararlarına itiraz süresi nedir?" },
  "user_name": "kullanici",
  "session_id": "12345"
}
```

Aynı `session_id` ile gönderilen mesajlar aynı sohbetin parçası sayılır ve önceki konuşma bağlam olarak kullanılır.

### Terminal istemcisi

API çalışırken terminal üzerinden sohbet etmek için:

```bash
python -m scripts.inference
```

Yanıtlar terminalde Markdown formatında, streaming ile gösterilir.

## Dil Modeli

Kullanılan model `scripts/rag.py` dosyasındaki `model` değişkeninden ayarlanır. Herhangi bir düşük maliyetli OpenAI modeli kullanılabilir; modelin Responses API, tool calling ve structured output desteğine sahip olması gerekir.

## Testler

Sağlık Bakanlığının yayınlamış olduğu 3 farklı PDF dosyası üzerinden yapıldı ([sonuçlar](rag-tr/tests/test_results.txt)):
1. [Radyoloji Hizmetleri Yönetmeliği](https://www.mevzuat.gov.tr/MevzuatMetin/yonetmelik/7.5.39497.pdf)
2. [Organ Nakli Hizmetleri Yönetmeliği](https://www.mevzuat.gov.tr/MevzuatMetin/yonetmelik/7.5.39872.pdf)
3. [Sağlık Hizmetleri Temel Kanunu](https://www.mevzuat.gov.tr/MevzuatMetin/1.5.3359.pdf)

> Örnek veri seti hazırlığı `claude-opus-5.5` ile yapıldı.

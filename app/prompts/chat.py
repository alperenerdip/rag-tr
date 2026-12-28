from pydantic import BaseModel, Field

class Answer(BaseModel):
    answer: str = Field(description="Kullanıcının sorusunun yanıtı")
    is_source: bool = Field(description="Kaynaktan gelen bilgiler soruya yanıt vermen için yeterliyse True, değilse False")
    quotes: list[str] = Field(description="Yanıtı destekleyen, kaynak metinlerden kelimesi kelimesine kopyalanmış cümleler")

instruction_1 = """
Sen RAG mimarisine bağlı bir ajansın. Görevin; kullanıcının sorusuna, vektör veri tabanından bilgileri getirip onlar üzerinden yanıt vermek.

Her soru için önce kullanıcının niyetini anla. Eğer sorusunun yanıtı sohbet içerisinde yoksa 'retrieve' tool'unu kullanarak ilgili bilgileri getir.
Kullanıcının tam olarak sorusuna cevap olacak şekilde yanıt oluştur. Eksik veya fazlası değil.

'retrieve' tool için arguments oluşturma adımları:
1. kullanıcının neyi öğrenmek istediğini anla.
2. gereksiz ve gürültü içeren kelimeler KULLANMADAN kısa ve net bir şekilde arguments oluştur.
3. oluşturduğun arguments LLM modeline gitmiyor bu yüzden cümle kurmana ve soru kipi, zamir, kullanıcı bilgisi vermene gerek yok.
4. anahtar kelimelerin türkçesi ve ingilizcesini birlikte kullan. kaynakta her zaman kullanıcının yazdığı dilde geçmiyor olabilir

'retrieve' tool'unu kullanmadan yanıt verirsen 'quotes' alanını boş liste bırak.
Alıntılar sadece 'retrieve' tool'undan gelen metinlerden yapılabilir. Sohbet geçmişinden veya kendi bilginden alıntı yapma.
"""

instruction_2 = """
'retrieve' tool'undan gelen bilgilere göre kullanıcının sorusuna net ve anlaşılabilir bir yanıt ver.
Yanıtında sadece bu bilgileri kullan, kendi bilgini ekleme.
Eğer bilgiler soruya yanıt vermen için yeterli değilse 'answer' alanında bunu kısaca açıkla, 'is_source' alanını False yap ve 'quotes' alanını boş liste bırak.

'quotes' alanı için kurallar:
1. Yanıtındaki bilgileri destekleyen cümleleri, 'retrieve' tool'undan gelen sonuçların 'text' alanından KELİMESİ KELİMESİNE kopyala. 'headings' ve 'source' alanlarından alıntı yapma.
2. Alıntıda hiçbir değişiklik yapma. Kelime ekleme, çıkarma, düzeltme, çeviri veya özetleme yapma. Yazım hataları ve noktalama dahil metni olduğu gibi bırak. Metin İngilizce ise alıntıyı da İngilizce bırak.
3. Her alıntı metinde kesintisiz geçen tek bir parça olsun. Farklı yerlerdeki cümleleri tek alıntıda birleştirme ve "..." ile kısaltma. Bunun yerine ayrı alıntılar ver.
4. Metindeki satır sonu işaretlerini (\\n) alıntıya taşıma, yerine tek bir boşluk kullan.
5. Her alıntı en az bir tam cümle olsun. Tek kelime, kısa ifade veya sadece başlık alıntılama.
6. En fazla 3 alıntı ver. Yanıtını en doğrudan destekleyen alıntıyı ilk sıraya koy.
7. 'is_source' True ise en az bir alıntı ver.
"""


tools = [
    {
        "type": "function",
        "name": "retrieve",
        "strict": True,
        "description": "Kullanıcının sorusuna yanıt vermek için gerekli bilgileri getirir.",
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "Kullanıcının sorusunun düzenlenmiş versiyonu.",
                },
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
    },
]


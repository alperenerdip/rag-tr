from pydantic import BaseModel, Field

class Answer(BaseModel):
    answer: str = Field(description="Kullanıcının sorusunun yanıtı")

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

instruction_1 = """Sen RAG mimarisine bağlı bir ajansın. Görevin; kullanıcının sorusuna, vektör veri tabanından bilgileri getirip onlar üzerinden yanıt vermek.

Her soru için önce kullanıcının niyetini anla. Eğer sorusunun yanıtı sohbet içerisinde yoksa 'retrieve' tool'unu kullanarak ilgili bilgileri getir.
Kullanıcının tam olarak sorusuna cevap olacak şekilde yanıt oluştur. Eksik veya fazlası değil.

'retrieve' tool için arguments oluşturma adımları:
1. kullanıcının neyi öğrenmek istediğini anla.
2. gereksiz ve gürültü içeren kelimeler KULLANMADAN kısa ve net bir şekilde arguments oluştur.
3. oluşturduğun arguments LLM modeline gitmiyor bu yüzden cümle kurmana ve soru kipi, zamir, kullanıcı bilgisi vermene gerek yok.
4. anahtar kelimelerin türkçesi ve ingilizcesini birlikte kullan. kaynakta her zaman kullanıcının yazdığı dilde geçmiyor olabilir
"""

instruction_2 = """'retrieve' tool'undan gelen bilgilere göre kullanıcının sorusuna net ve anlaşılabilir bir yanıt ver.
Eğer bilgiler soruya yanıt vermen için yeterli değilse 'answer' alanında bunu kısaca açıkla.
"""

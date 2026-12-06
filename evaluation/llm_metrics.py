import os
import json
from dotenv import load_dotenv
from redis import Redis
from dataclasses import dataclass
from openai import OpenAI
from pydantic import BaseModel, Field
from evaluation.datasets.test_data import test_A, test_b
load_dotenv()

API = os.getenv("OPENAI_API_KEY")
R_URL = os.getenv("R_URL")

client = OpenAI(api_key=API)
r = Redis.from_url(R_URL, decode_responses=True)

main_model_prompt = """
Sen RAG mimarisinde görev alan bir modelsin.
Amacın kullanıcının sorusuna verilen bilgilerden yararlanarak yanıt vermek.

Yanıt Kuralları:
1. Kullanıcının sorusunun net cevabını vermelisin. Daha fazlasını veya eksiğini değil.
2. Eğer gelen metinde sorunun yanıtı yoksa bunu belirt. Cevap uydurmak yasak.
"""

ff_model_prompt = """
Sen LLM-as-a-Judge mimarisinin modelisin. 
Görevin; modelin yanıtı ve ilgili metni inceleyerek modelin cevabının bağlam ile ilgisini incelemen.
Modelin halisünasyon görüp görmediğini ölçmeye çalışıyoruz. Nihai hedef bu.
"""

c_model_prompt = """
Sen LLM-as-a-Judge mimarisinin modelisin. 
Görevin; kullanıcı sorusu, modelin yanıtı ve ilgili metni inceleyerek modelin yanıtının doğruluğunu incelemen.
Modelin verdiği cevapların doğruluğu ölçmek nihai hedefimiz.
"""

model = "gpt-6-luna"

class Faithfulness(BaseModel):
    score: float = Field(description="Dürüstlük skoru. 0-1 arasında. 0 = tamamen halisünasyon. 1 = tamamen metne dayalı cevap")
    
class Correctness(BaseModel):
    score: float = Field(description="Doğruluk skoru. 0-1 arasında. 0 = tamamen hatalı. 1 = mutlak doğru.")
    
@dataclass
class XY:
    x: str
    y: list[str]
    
def dataset():
    for tupl in zip(test_A, test_b):
        user_prompt, y_tuple = tupl
        parents = []
        for y in y_tuple:
            key = f"parent:{y}"
            parents.append(r.hget(key, "text"))
    
        yield XY(user_prompt, parents)
        
def generate_inputs(ds: XY) -> str:
    joined_text = " ".join(ds.y)
    query = f"""
    Kullanıcının sorusu: {ds.x}
    
    İlgili metin: {joined_text}
    """
    input = [{"role": "user", "content": query}]
    
    return json.dumps(input, ensure_ascii=False)
    
def main_model_call(input) -> str:
    response = client.responses.create(
        model=model,
        input=input,
        store=False,
        instructions=main_model_prompt
    )
    
    return response.output_text

def gen_input_for_metrics(main_model_response: str, user_prompt: str, rets: str) -> tuple[str, str]:
    ff_input = f"""
    Model yanıtı: {main_model_response}
    
    İlgili metin: {rets}
    """
    
    c_input = f"""
    Kullanıcının sorusu: {user_prompt}
    
    Model yanıtı: {main_model_response}
    
    İlgili metin: {rets}
    """

    return ff_input, c_input
    
def ff_model_call(input) -> float:
    response = client.responses.parse(
        model=model,
        input=input,
        store=False,
        instructions=ff_model_prompt,
        text_format=Faithfulness
    )

    return response.output_parsed.score
    
def cor_model_call(input) -> float:
    response = client.responses.parse(
        model=model,
        input=input,
        store=False,
        instructions=c_model_prompt,
        text_format=Correctness
    )
    
    return response.output_parsed.score

def main():
    ddataset = dataset()
    ff_totals = c_totals = 0
    n = len(test_A)
    for i, ds in enumerate(ddataset):
        input_list = generate_inputs(ds)
        main_response = main_model_call(input_list)
        ff_input, c_input = gen_input_for_metrics(main_response, ds.x, ds.y)
        ff_score = ff_model_call(ff_input)
        c_score = cor_model_call(c_input)
        ff_totals += ff_score
        c_totals += c_score
        
        print(f"örnek {i} - ff_score {ff_score} - c_score {c_score}")
        
    avg_ff = round((ff_totals / n)*100, 2)
    avg_c = round((c_totals / n)*100, 2)
    
    with open("evaluation/results/llm_metrics_results.txt", "a", encoding="utf-8") as f:
        f.write(f"=========== EVALUATION LLM METRICS RESULTS Toplam {n} örnek ===========\n")
        f.write(f"Faithfulness: %{avg_ff}\n")
        f.write(f"Correctness: %{avg_c}\n")
        f.write("\n")


if __name__ == "__main__":
    main()

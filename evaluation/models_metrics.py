import json
from redis import Redis
from openai import OpenAI
from app.config import Settings
from dataclasses import dataclass
from qdrant_client import QdrantClient
from pydantic import BaseModel, Field
from app.services.nli import NLIService
from app.services.retrieval import Retriever
from app.ml.models import build_nli, build_models
from evaluation.datasets.test_data import test_A, test_b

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
    parent_keys: list[str]
    
class Evaluation:
    def __init__(self, test_X: list[str], test_y: list[tuple]):
        self.config = Settings()
        self.r = Redis.from_url(self.config.r_url, decode_responses=True)
        self.client = OpenAI(api_key=self.config.openai_api_key.get_secret_value())
        self.q_client = QdrantClient(url=self.config.q_url)
        self.test_X = test_X
        self.test_y = test_y
        self.models = build_models(self.config)
        self.retriever = Retriever(self.config, self.models, self.q_client)
        self.nlis = NLIService(build_nli(self.config))
        
    def _validation(self) -> None:
        assert len(self.test_X) == len(self.test_y), f"X ve y setleri eşit büyüklükte değil. X:{len(self.test_X)} - y:{len(self.test_y)}"
        for i, y in enumerate(self.test_y):
            assert isinstance(y, tuple), f"{i}. y item'ı yanlış tipte: {y!r}"
        
    def _dataset(self):
        for tupl in zip(self.test_X, self.test_y):
            user_prompt, y_tuple = tupl
            parents = []
            parent_keys = []
            for y in y_tuple:
                key = f"parent:{y}"
                parents.append(self.r.hget(key, "text"))
                parent_keys.append(key)
                
            yield XY(user_prompt, parents, parent_keys)
        
    def _generate_inputs(self, ds: XY) -> str:
        joined_text = " ".join(ds.y)
        query = f"""
        Kullanıcının sorusu: {ds.x}
        
        İlgili metin: {joined_text}
        """
        input = [{"role": "user", "content": query}]
        
        return json.dumps(input, ensure_ascii=False)
    
    def _main_model_call(self, input) -> str:
        response = self.client.responses.create(
            model=model,
            input=input,
            store=False,
            instructions=main_model_prompt
        )
        
        return response.output_text

    def _gen_input_for_metrics(self, main_model_response: str, user_prompt: str, rets: str) -> tuple[str, str]:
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
    
    def _ff_model_call(self, input) -> float:
        response = self.client.responses.parse(
            model=model,
            input=input,
            store=False,
            instructions=ff_model_prompt,
            text_format=Faithfulness
        )

        return response.output_parsed.score
    
    def _cor_model_call(self, input) -> float:
        response = self.client.responses.parse(
            model=model,
            input=input,
            store=False,
            instructions=c_model_prompt,
            text_format=Correctness
        )
        
        return response.output_parsed.score

    def nli(self, user_prompt: str, answer: str) -> str | None:
        rets = self.retriever.retrieve(user_prompt)
        parent_id = self.nlis.get_relevant_pid(rets, answer)
        
        return parent_id

    def eval(self):
        self._validation()
        dataset = self._dataset()
        
        ff_totals = c_totals = nli_score = 0
        n = len(self.test_X)
        for i, ds in enumerate(dataset):
            input_list = self._generate_inputs(ds)
            main_response = self._main_model_call(input_list)
            
            parent_id = self.nli(ds.x, main_response)
            if parent_id:
                pid = f"parent:{parent_id}"
                if pid in ds.parent_keys:
                    nli_score += 1
                    
            ff_input, c_input = self._gen_input_for_metrics(main_response, ds.x, " ".join(ds.y))
            ff_score = self._ff_model_call(ff_input)
            c_score = self._cor_model_call(c_input)
            ff_totals += ff_score
            c_totals += c_score
            
            print(f"örnek {i} - ff_score {ff_score} - c_score {c_score}")
        
        avg_nli_score = round((nli_score / n)*100, 2)
        avg_ff = round((ff_totals / n)*100, 2)
        avg_c = round((c_totals / n)*100, 2)
        
        with open("evaluation/results/llm_metrics_results.txt", "a", encoding="utf-8") as f:
            f.write(f"=========== EVALUATION LLM & NLI METRICS RESULTS - {n} Örnek ===========\n")
            f.write(f"Faithfulness: %{avg_ff}\n")
            f.write(f"Correctness: %{avg_c}\n")
            f.write(f"NLI Success Rate: %{avg_nli_score}\n")
            f.write("\n")


def main():    
    evaluation = Evaluation(test_A, test_b)
    evaluation.eval()
    
if __name__ == "__main__":
    main()

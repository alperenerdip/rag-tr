import json
import pytest
import types
from unittest.mock import Mock
from app.domain import Chunk, Source
from dataclasses import asdict, dataclass
from app.services.chat import normalize, citation, ChatService, TokenEvent, ErrorEvent, ModelResult

@dataclass
class CitationTestData:
    quote: str
    source_text: str
    file_name: str
    headings: list[str]


@pytest.mark.parametrize("raw, expected", [
    ("\n- İI \'ğçğ\'\n ", "iı ğçğ"),
    ("- \'yapay zeka\'\n \"yapay zeka\" ", "yapay zeka yapay zeka")
])
def test(raw, expected):
    assert normalize(raw) == expected    


@pytest.fixture
def get_test_data() -> list[CitationTestData]:
    with open("tests/datas/citation_data.jsonl", "r", encoding="utf-8") as f:
        data_list = []
        for row in f:
            data = json.loads(row)
            data_list.append(
                CitationTestData(
                    quote=data["quote"],
                    source_text=data["text"],
                    file_name=data["source"],
                    headings=data["headings"]
                )
            )
        
        return data_list
    

def test_citation(get_test_data): # None döndürmesi gereken örnekler de koymak lazım.
    for data in get_test_data:
        chunk = Chunk(id="0", text=data.source_text, source=data.file_name, headings=data.headings, chunk_no=0)
        source = Source(data.file_name, data.headings)
        
        assert citation(data.quote, [chunk]).headings == source.headings
        assert citation(data.quote, [chunk]).file_name == source.file_name
        
        
@pytest.fixture
def service():    
    session_store = Mock()
    session_store.get_chat_history.return_value = None
    
    log_store = Mock()
    
    config = types.SimpleNamespace(llm_model="")
    
    return ChatService(
        config=config,
        client=None,
        ss=session_store,
        retriever=None,
        rl=None,
        ls=log_store
    )
    

def test_chat_stores_after_error_event(monkeypatch, service):
    fake_model_call = Mock(side_effect=[[ErrorEvent("message")]])
    monkeypatch.setattr(service, "model_call", fake_model_call)
    
    response = service.chat(session_id="0", user_name="test", prompt="mock")
    
    res_list = list(response)    
    # döngü içinde assert yapmıyorum çünkü boş liste gelirse döngüye girilmez ve assert çalışmaz.
    # yani pass edilmiş olur ve test hata vermez. bunu kesinlikle istemeyiz. 
    assert res_list == [ErrorEvent("message")]
    assert service.log_store.save_log.call_args.args[0].status == "error"
    
    # streaming başlamadan error event geldiği için chat geçmişi kaydedilmemeli, add_tokens çalışmamalı
    service.session_store.add_tokens.assert_not_called()
    service.session_store.save_chat.assert_not_called()
    
    
def test_model_call_after_exception_without_starting_stream(service):
    fake_client = Mock()
    fake_client.responses.stream.side_effect = [RuntimeError("error")]
    
    response = service.model_call(client=fake_client, model="", retriever=None, input_list=None)
    res_list = list(response)
    
    # model üretmeye başlamadan hata olduğu senaryo. 
    assert len(res_list) == 1
    assert isinstance(res_list[0], ErrorEvent)
    

class FakeStream:
    def __init__(self, events, final_response=None):
        self.events = events
        self.final_response = final_response
    
    def __enter__(self):
        return self
    
    def __exit__(self, *args):
        return False
    
    def __iter__(self):
        for e in self.events:
            if isinstance(e, Exception):
                raise e
            else:
                yield e
    
    def get_final_response(self):
        return self.final_response

def test_exception_model_call_after_yielding_few_tokens(service):
    event = types.SimpleNamespace(type="response.output_text.delta", delta="delta")
    events = [event, event, RuntimeError("error")]
    fake_stream = FakeStream(events=events)
    
    fake_client = Mock()
    fake_client.responses.stream.return_value = fake_stream
    
    response = service.model_call(client=fake_client, model="", retriever=None, input_list=None)
    res_list = list(response)
    
    assert len(res_list) == 3
    assert isinstance(res_list[-1], ErrorEvent)
    
    
def test_model_call_error_event_by_event_type(service):
    event1 = types.SimpleNamespace(type="error", message="fake error")
    event2 = types.SimpleNamespace(type="response.refusal.delta", delta="fake delta")
    events = [event1, event2, RuntimeError("fake runtime error")]
    fake_stream = FakeStream(events)
    
    fake_client = Mock()
    fake_client.responses.stream.return_value = fake_stream
    
    response = service.model_call(client=fake_client, model="", retriever=None, input_list=None)
    res_list = list(response)
    
    assert len(res_list) == 3
    assert isinstance(res_list[0], ErrorEvent)
    assert isinstance(res_list[1], ErrorEvent)
    assert isinstance(res_list[2], ErrorEvent)
    
    
@pytest.fixture
def tool_call_turn(service):
    function_call = types.SimpleNamespace(type="function_call", call_id="call_1", arguments='{"prompt": "rag nedir"}')
    
    first_stream = FakeStream(
        events=[types.SimpleNamespace(type="response.function_call_arguments.done")],
        final_response=types.SimpleNamespace(
            output=[function_call],
            usage=types.SimpleNamespace(input_tokens=100, output_tokens=10)
        )
    )
    
    second_stream = FakeStream(
        events=[
            types.SimpleNamespace(type="response.output_text.delta", delta="RAG "),
            types.SimpleNamespace(type="response.output_text.delta", delta="budur")
        ],
        final_response=types.SimpleNamespace(
            output_parsed=types.SimpleNamespace(answer="RAG budur", is_source=True, quotes=["alıntı"]),
            usage=types.SimpleNamespace(input_tokens=7, output_tokens=3)
        )
    )
    
    client = Mock()
    client.responses.stream.side_effect = [first_stream, second_stream]
    
    # model_call sonuçlara asdict uyguladığı için retriever gerçek Chunk döndürmeli.
    chunk = Chunk(id="0", text="chunk text", headings=["head"], source="file.pdf", chunk_no=0)
    retriever = Mock()
    retriever.retrieve.return_value = [chunk]
    
    # list() ile generator'u sonuna kadar tüketmeliyiz yoksa kodun kalanı çalışmaz
    results = list(service.model_call(client, "", retriever, [{"role": "user", "content": "soru"}]))
    
    return types.SimpleNamespace(results=results, client=client, retriever=retriever, chunk=chunk, function_call=function_call)


def test_model_call_retrieves_with_model_arguments(tool_call_turn):
    # function tool, modelin ürettiği argument'larla tam bir kez çağrılır.
    tool_call_turn.retriever.retrieve.assert_called_once_with(prompt="rag nedir")


def test_model_call_sends_tool_output_to_second_request(tool_call_turn):
    # tool çıktısı ikinci request ile modele iletilir.
    calls = tool_call_turn.client.responses.stream.call_args_list # call_args_list -> bir Mock'a yapılan tüm çağrıların sıralı listesi
    # stream iki kere çağırılmalı
    assert len(calls) == 2
    
    # ilk request'in input'u burada kontrol edilemez: Mock kopya değil referans saklar
    # ve model_call aynı listeyi sonradan değiştirir.
    user_message, function_call, tool_output = calls[1].kwargs["input"]
    
    assert user_message == {"role": "user", "content": "soru"}
    assert function_call == tool_call_turn.function_call
    
    # call_id, bu çıktının hangi function_call'a ait olduğunu modele söyler. ikisi aynı olmalı.
    assert tool_output["type"] == "function_call_output"
    assert tool_output["call_id"] == "call_1"
    
    # string yerine parse edilmiş halini karşılaştırıyoruz. böylece test JSON'un boşluk gibi detaylarına bağlanmaz.
    assert json.loads(tool_output["output"]) == [asdict(tool_call_turn.chunk)]


def test_model_call_yields_tokens_then_result_after_tool_call(tool_call_turn):
    # önce ikinci stream'in token'ları, en sonda ModelResult gelir.
    # listenin tamamını karşılaştırmak, fazladan bir ErrorEvent gelmediğini de garanti eder.
    assert tool_call_turn.results == [
        TokenEvent("RAG "),
        TokenEvent("budur"),
        ModelResult(
            answer="RAG budur",
            is_source=True,
            input_token=107, # 100 + 7 -> iki request'in toplamı
            output_token=13, # 10 + 3  -> aynı şekilde
            tool_outputs=[tool_call_turn.chunk],
            tool_arg={"prompt": "rag nedir"},
            quotes=["alıntı"]
        )
    ]


def test_model_call_response_without_tool_calling(service):
    stream = FakeStream(
        events=[types.SimpleNamespace(type="response.output_text.delta", delta="delta")],
        final_response=types.SimpleNamespace(
            usage=types.SimpleNamespace(input_tokens=100, output_tokens=10),
            output_parsed=types.SimpleNamespace(quotes=[], answer="delta", is_source=True)
        )
    )
    
    client = Mock()
    retriever = Mock() # retrieve yapmadığını kontrol edebilmek için Mockladık
    
    client.responses.stream.return_value = stream
    
    response = service.model_call(client, "", retriever, [{"role": "user", "content": "prompt"}])
    res_list = list(response)
    
    
    retriever.retrieve.assert_not_called()
    client.responses.stream.assert_called_once()
    
    assert len(res_list) == 2
    assert res_list[0] == TokenEvent("delta")
    assert res_list[1] == ModelResult(
        answer="delta",
        is_source=True,
        input_token=100,
        output_token=10,
        tool_outputs=[],
        tool_arg=None,
        quotes=None # [] or None sonucu None
    )   
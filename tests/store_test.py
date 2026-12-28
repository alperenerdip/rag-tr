import json
import types
import pytest
from fakeredis import FakeRedis
from app.domain import Log, Source
from app.stores.log_store import LogStore
from app.stores.rate_limiter import RateLimiter
from app.stores.session_store import SessionStore

ss_config = types.SimpleNamespace(session_ttl_seconds=3600)
rl_config = types.SimpleNamespace(rate_limit_per_min=5, rate_expire_sec=60)

@pytest.fixture
def fr():
    fr = FakeRedis(decode_responses=True)
    yield fr
    fr.flushall()
    fr.close()
    
    
@pytest.fixture
def session_store(fr) -> SessionStore:
    return SessionStore(ss_config, fr)

@pytest.fixture
def rate_limiter(fr) -> RateLimiter:
    return RateLimiter(rl_config, fr)


def test_rl_1(rate_limiter):
    for i in range(rl_config.rate_limit_per_min*2):
        is_ok, ttl = rate_limiter.rate("test")
        
        if i+1 > rl_config.rate_limit_per_min:
            assert is_ok is False
            assert ttl > 0
            assert ttl <= rl_config.rate_expire_sec
        else:
            assert is_ok is True
            assert ttl == -1
            
    is_ok2, ttl2 = rate_limiter.rate("test2")
    
    assert is_ok2 is True
    assert ttl2 == -1
    
    
def test_token_usage(session_store):    
    session_store.add_tokens("test123", 1200, 430)
    usage = session_store.get_token_usage("test123")
    
    assert usage.total_input_tokens == 1200
    assert usage.total_output_tokens == 430
    assert usage.total_tokens == 1630
    
    session_store.add_tokens("test123", 700, 270)
    usage2 = session_store.get_token_usage("test123")
    
    assert usage2.total_input_tokens == 1900
    assert usage2.total_output_tokens == 700
    assert usage2.total_tokens == 2600
    
    usage3 = session_store.get_token_usage("none")
    
    assert usage3.total_input_tokens == 0
    assert usage3.total_output_tokens == 0
    assert usage3.total_tokens == 0


def test_session_save(session_store, fr):
    session_store.save_session("test1", "mock")
    session_key = f"session:test1"
    
    ttl = fr.ttl(session_key)
    
    assert ttl > 0
    assert ttl <= ss_config.session_ttl_seconds
    
    first_d = fr.hgetall(session_key)

    session_store.save_session("test1", "mock")
    
    second_d = fr.hgetall(session_key)
    
    assert first_d["created_at"] == second_d["created_at"]
    
    
def test_sesssion_save_chat(session_store, fr):    
    session_store.save_chat("test1", "prompt", "answer")    
    chat_history = session_store.get_chat_history("test1")
    chat_key = f"chat:test1"
    ttl = fr.ttl(chat_key)
    
    assert chat_history is not None
    assert len(chat_history) == 2
    assert chat_history[0]["role"] == "user"
    assert chat_history[0]["content"] == "prompt"
    assert chat_history[1]["role"] == "assistant"
    assert chat_history[1]["content"] == "answer"
    assert ttl > 0
    assert ttl <= ss_config.session_ttl_seconds
    
    # boş chat key ile çağırıyorum yani None dönmeli
    none_chat_history = session_store.get_chat_history("none")
    
    assert none_chat_history is None


def test_save_log(tmp_path):
    folder_path = tmp_path
    
    log_config = types.SimpleNamespace(log_dir=folder_path)
    log_store = LogStore(log_config)
    
    tr_chars = "İüğşçI"
    session_id = "test123"
    user_name = "user1"
    log = Log(
        status="success",
        created_at="20261232-1424",
        session_id=session_id,
        user_name=user_name,
        user_prompt=tr_chars,
        input_tokens=150,
        output_tokens=140,
        model_answer="answer1"
    )
    log_store.save_log(log)
    
    log2 = Log(
        status="success",
        created_at="20261232-1425",
        session_id=session_id,
        user_name=user_name,
        user_prompt=tr_chars,
        input_tokens=460,
        output_tokens=220,
        model_answer="answer2",
        model_arg="model_args",
        tool_retrieves=["tool_rets1", "tool_rets2", "tool_rets3"],
        source=Source("file_name", ["head1", "head2"])      
    )
    log_store.save_log(log2)
    
    assert folder_path.is_dir() is True # testi test
    
    files = folders = 0
    for _, dirs, file_names in folder_path.walk():
        files += len(file_names)
        folders += len(dirs)
        
    assert files == 1
    assert folders == 1
    
    file_name = next(folder_path.iterdir()).name
    
    file_path = f"{folder_path}/{file_name}"
    file_name = f"{file_path}/{session_id}-{user_name}.jsonl"
    row_count = 0
    with open(file_name, "r", encoding="utf-8") as f:
        for row in f:
            row_count += 1
            item = json.loads(row)
            assert tr_chars == item["user_prompt"]
    
    assert row_count == 2


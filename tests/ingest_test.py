import types
import pytest
from unittest.mock import Mock
from io import BytesIO
from app.services.ingest import IngestionService, IngestValidationError, ValidationResult

config = types.SimpleNamespace(
    collection_name="non-pc-test",
    embed_dim=768,
    save_chunks=False,
    max_file_number=10,
    max_file_size_mb=1,
    supported_files={".pdf", ".xlsx", ".docx", ".pptx"}
)

@pytest.fixture
def files():
    # geçmesi gerekenler
    file1 = types.SimpleNamespace(name="test1.PDF", data=BytesIO(b"\x00" * 100))
    file2 = types.SimpleNamespace(name="test2.Pdf", data=BytesIO(b"\x00" * 100))
    file3 = types.SimpleNamespace(name="test3.XLSX", data=BytesIO(b"\x00" * 100))
    file4 = types.SimpleNamespace(name="test4.Docx", data=BytesIO(b"\x00" * 100))
    file5 = types.SimpleNamespace(name="test5.PPTX", data=BytesIO(b"\x00" * (1024*1024-1))) 
    
    # file format nedeniyle kalması gerekenler
    file6 = types.SimpleNamespace(name="test6.xls", data=BytesIO(b"\x00" * 10))
    file7 = types.SimpleNamespace(name="test7.txt", data=BytesIO(b"\x00" * 10))
    
    # file size nedeniyle kalması gerekenler
    file8 = types.SimpleNamespace(name="test8.pdf", data=BytesIO(b"\x00" * (1024*1024+1)))
    file9 = types.SimpleNamespace(name="test9.pptx", data=BytesIO(b"\x00" * (1024*1024)))
    
    return [file1, file2, file3, file4, file5, file6, file7, file8, file9]


@pytest.fixture
def service():
    models = types.SimpleNamespace(dense_model=None, sparse_model=None)
    chunkings = types.SimpleNamespace(tokenizer_model=None, tokenizer=None, chunker=None)
    
    return IngestionService(
        config=config,
        models=models,
        chunkings=chunkings,
        client=None,
        converter=None
    )
    
    
def test_ingest_file_format_and_file_size(service, files):
    validation_result = service._validate(files)
    assert len(validation_result.accepted) == 5
    assert len(validation_result.rejected) == 4
    
    # kabul edilen dosyalar kapanmamış olmalı.
    for file in validation_result.accepted:
        assert file.data.closed is False
        
    assert validation_result.rejected[0].name == "test6.xls"
    assert validation_result.rejected[1].name == "test7.txt"
    assert validation_result.rejected[2].name == "test8.pdf"
    assert validation_result.rejected[3].name == "test9.pptx"
    
    assert validation_result.rejected[0].reason == "Desteklenmeyen dosya türü."
    assert validation_result.rejected[1].reason == "Desteklenmeyen dosya türü."
    assert validation_result.rejected[2].reason == f"{config.max_file_size_mb}MB ve üzeri dosya boyutu."
    assert validation_result.rejected[3].reason == f"{config.max_file_size_mb}MB ve üzeri dosya boyutu."

    # reddedilen dosyalar gerçekten kapandı mı kontrolü
    for i in range(5,9):
        assert files[i].data.closed is True

def test_max_file_count(service, files):
    file = types.SimpleNamespace(name="test10.pdf", data=BytesIO(b"\x00" * 10))
    file2 = types.SimpleNamespace(name="test11.pptx", data=BytesIO(b"\x00" * 10))
    files.append(file)
    
    # 10. dosyada error fırlatılıyor mu kontrolü
    val_result = service._validate(files)
    assert isinstance(val_result, ValidationResult)
    assert len(val_result.accepted) + len(val_result.rejected) == 10
    
    files.append(file2) # artık 11 file var. error vermeli.
    
    with pytest.raises(IngestValidationError):
        service._validate(files)
        

def test_ingest_continues_after_failure(monkeypatch, service):
    files = [
        types.SimpleNamespace(name="a.pdf", data=BytesIO(b"\x00" * 10)), # başarılı
        types.SimpleNamespace(name="b.pdf", data=BytesIO(b"\x00" * 10)), # hatalı
        types.SimpleNamespace(name="c.pdf", data=BytesIO(b"\x00" * 10)), # hatalı
        types.SimpleNamespace(name="d.txt", data=BytesIO(b"\x00" * 10)), # rejected
        types.SimpleNamespace(name="e.jpeg", data=BytesIO(b"\x00" * 10)), # rejected
    ]

    # rejected olanlar zaten _ingest_file'a gitmediği için sadece başarılı ve fail olanlar için side_effect oluşturuyoruz
    fake = Mock(side_effect=[None, RuntimeError("error"), RuntimeError("error")])
    
    # _ingest_file'ın ingest methoduna fake error vermesini istiyoruz ki error durumunda doğru çalışıyor mu kontrol edebilelim
    monkeypatch.setattr(service, "_ingest_file", fake)
    
    results = service.ingest(files)
    
    assert results.succeeded == ["a.pdf"]
    assert len(results.failed) == 2
    assert results.failed[0].name == files[1].name
    assert results.failed[1].name == files[2].name
    assert len(results.rejected) == 2
    assert results.rejected[0].name == files[3].name
    assert results.rejected[1].name == files[4].name
    
    assert fake.call_count == 3
    
    
def test_chunk_ids_unique_across_files(service):
    chunk1 = types.SimpleNamespace(meta=(types.SimpleNamespace(headings=["head1"])))
    chunk2 = types.SimpleNamespace(meta=(types.SimpleNamespace(headings=["head2"])))
    chunk3 = types.SimpleNamespace(meta=(types.SimpleNamespace(headings=["head3"])))
    
    fake_chunker = Mock()
    fake_chunker.chunk.return_value = [chunk1, chunk2, chunk3]
    fake_chunker.contextualize.return_value = "text"

    service.chunker = fake_chunker
        
    chunk_list1 = service._chunk(None, "file1")
    chunk_list2 = service._chunk(None, "file2")
    chunk_list3 = service._chunk(None, "file2") # aynı dosya aynı data ile aynı id oluşması kontrolü için
    
    for c1, c2, c3 in zip(chunk_list1, chunk_list2, chunk_list3):
        assert c1.id != c2.id # farklı dosyaların aynı sıradaki chunkları aynı ID'ye sahip olmamalı
        assert c2.id == c3.id # aynı dosya ingest edildiğinde kopya oluşmamalı bu yüzden aynı ID olmalı
        
    
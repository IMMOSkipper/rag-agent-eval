from app.config import Settings

def test_defaults_without_env_file():
    s = Settings(_env_file=None)

    assert s.threshold == 0.5
    assert s.top_k == 5
    assert s.rerank_top_n == 3
    assert s.max_upload_bytes == 10 * 1024 * 1024
    assert s.sse_max_rounds == 180
    assert s.sse_poll_interval == 1.0

def test_env_overrides_defults(monkeypatch):
    monkeypatch.setenv("THRESHOLD", "0.7")
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "2048")

    s = Settings(_env_file=None)

    assert s.threshold == 0.7
    assert s.max_upload_bytes == 2048


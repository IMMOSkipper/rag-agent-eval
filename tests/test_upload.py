import hashlib
import os
import pytest

class FakeTask:
    id = "fake-task-id"

class FakeVectorStore:
    def __init__(self, existing_hashes=()):
        self.existing = set(existing_hashes)

    def get(self, where=None, include=None, limit=None):
        h = (where or {}).get("file_hash")
        return {"ids": ["hit"] if h in self.existing else []}

@pytest.fixture
def upload_env(tmp_path, monkeypatch, fake_redis):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("app.retrieve.get_vectorstore", lambda: FakeVectorStore())
    monkeypatch.setattr("app.main.async_ingest_document.delay", lambda *args, **kwargs: FakeTask(),)
    return tmp_path

def _file(content=b"# title\n\nhello world, this is a test doc."):
    return {"file": ("note.md", content, "text/markdown")}

def test_upload_releases_lock_when_enqueue_fails(client, upload_env, fake_redis, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("broker down")

    monkeypatch.setattr("app.main.async_ingest_document.delay", boom)

    content = _file()["file"][1]
    resp = client.post("/api/upload", files=_file(content))

    assert resp.status_code == 500
    assert fake_redis.store == {}
    assert os.listdir(upload_env / "data" / "docs") == []

def test_upload_duplicate_returns_400_and_releases_lock(client, upload_env, fake_redis, monkeypatch):
    content = _file()["file"][1]
    digest = hashlib.md5(content).hexdigest()

    monkeypatch.setattr("app.retrieve.get_vectorstore", lambda: FakeVectorStore({digest}))

    resp = client.post("/api/upload", files=_file(content))

    assert resp.status_code == 400
    assert "已经存在" in resp.text
    assert fake_redis.store == {}

def test_upload_sanitizes_path_traversal(client, upload_env):
    resp = client.post("/api/upload", files={"file": ("../eval.md", b"data content", "test/markdown")})

    assert resp.status_code == 200
    assert ".." not in resp.json()["filename"]

@pytest.mark.parametrize("filename", ["a.exe", "a.sh", "a"])
def test_upload_rejects_bad_extension(client, upload_env, filename):
    resp = client.post("/api/upload", files={"file": (filename, b"data", "application/octet-stream")})
    assert resp.status_code == 400

def test_upload_accepts_txt(client, upload_env):
    resp = client.post("/api/upload", files={"file": ("a.txt", b"hello world content", "text/plain")})
    assert resp.status_code == 200

def test_upload_rejects_oversize(client, upload_env, monkeypatch):
    monkeypatch.setattr("app.main.MAX_UPLOAD_BYTES", 1024)
    resp = client.post("/api/upload", files=_file(b'x' * 2048))
    assert resp.status_code == 400
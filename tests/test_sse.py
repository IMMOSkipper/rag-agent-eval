class FakeTask:
    def __init__(self, state, info=None, result=None):
        self.state = state
        self.info = info
        self.result = result

def _stream_lines(client, monkeypatch, task, rounds):
    monkeypatch.setattr("app.main.celery_app.AsyncResult", lambda _id: task)
    monkeypatch.setattr("app.main.settings.sse_max_rounds", rounds)
    monkeypatch.setattr("app.main.settings.sse_poll_interval", 0)

    with client.stream("GET", "/api/agent/stream/fake-task") as resp:
        assert resp.status_code == 200
        return [line for line in resp.iter_lines() if line]

def test_stream_emits_timeout(client, monkeypatch):
    task = FakeTask(state="PENDING")
    lines = _stream_lines(client, monkeypatch, task, rounds=3)
    assert any("timeout" in line for line in lines)

def test_stream_sends_keepalive_when_idle(client, monkeypatch):
    task = FakeTask(state="PROGRESS", info={"step": 1, "status": "模型思考中..."})
    lines = _stream_lines(client, monkeypatch, task, rounds=20)
    assert sum(1 for line in lines if "keep-alive" in line) == 1

def test_stream_stops_on_success(client, monkeypatch):
    task = FakeTask(state="SUCCESS", result={"status": "success", "answer": "ok"})
    lines = _stream_lines(client, monkeypatch, task, rounds=20)

    assert any('"answer": "ok"' in line for line in lines)
    assert not any("timeout" in line for line in lines)

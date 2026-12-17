def test_chat_502_when_model_failed(client, monkeypatch):
    monkeypatch.setattr("app.main.ask_rag", lambda query, model_name: ("调用大模型失败: timeout", "", []))
    resp = client.post("/api/chat", json={"query": "测试问题"})
    assert resp.status_code == 502
    assert "upstream_model_failed" in resp.text

def test_chat_200(client, monkeypatch):
    monkeypatch.setattr("app.main.ask_rag", lambda query, model_name: ("这是答案", "这是上下文", []))
    resp = client.post("/api/chat", json={"query": "测试问题"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["data"]["answer"] == "这是答案"

def test_chat_rejects_blank_query(client):
    resp = client.post("/api/chat", json={"query": "   "})
    assert resp.status_code == 400
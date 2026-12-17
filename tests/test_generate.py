from app.generate import ask_rag

class FakeDoc:
    def __init__(self, text):
        self.page_content = text

def test_model_error_returns_three_tuple(monkeypatch):
    monkeypatch.setattr("app.generate.get_relevant_docs", lambda q: [FakeDoc("上下文")])

    class BoomClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    raise RuntimeError("upstream timeout")

    monkeypatch.setattr("app.generate.client", BoomClient())

    result = ask_rag("任意问题")

    assert isinstance(result, tuple)
    assert len(result) == 3
    answer, context, docs = result
    assert answer.startswith("调用大模型失败")
    assert docs == []

def test_no_context_returns_three_tuple(monkeypatch):
    monkeypatch.setattr("app.generate.get_relevant_docs", lambda q: [])

    answer, context, docs = ask_rag("库里没有的问题")

    assert "无法回答" in answer
    assert docs == []
from app.retrieve import get_relevant_docs

class FakeDoc:
    def __init__(self, text):
        self.page_content = text
        self.metadata = {"source": "a.md"}

class FakeDB:
    def __init__(self, pairs):
        self.pairs = pairs

    def similarity_search_with_score(self, query, **kwargs):
        return self.pairs

def test_vectorstore_is_lazy():
    import app.retrieve
    assert app.retrieve._vectorstore == None

def test_threshold_filters_low_score_docs(monkeypatch):
    pairs = [(FakeDoc("高分块"), 0.2), (FakeDoc("低分块"), 0.9)]
    monkeypatch.setattr("app.retrieve.get_vectorstore", lambda: FakeDB(pairs))
    docs = get_relevant_docs("问题", use_rerank=False)
    assert [d.page_content for d in docs] == ["高分块"]
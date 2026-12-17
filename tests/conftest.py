import os

os.environ.setdefault("OPENAI_API_KEY", "sk-test-not-used")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")

import pytest

class FakeRedis:
    """只实现测试用到的命令，避免连真实 Redis"""

    def __init__(self):
        self.store = {}

    def set(self, key, value, nx=False, ex=None):
        if nx and key in self.store:
            return None
        self.store[key] = value
        return True

    def get(self, key):
        return self.store.get(key)

    def delete(self, key):
        return 1 if self.store.pop(key, None) is not None else 0

    def setex(self, key, ttl, value):
        self.store[key] = value
        return True

@pytest.fixture
def fake_redis(monkeypatch):
    fake = FakeRedis()
    monkeypatch.setattr("app.main.r", fake)
    return fake

@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient
    from app.main import app
    return TestClient(app, raise_server_exceptions=False)

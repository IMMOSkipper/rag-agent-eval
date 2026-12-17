from app.celery_app import celery_app
from app.ingest import async_ingest_document
from app.agent import async_run_agent

def test_ingest_task_limits():
    assert async_ingest_document.soft_time_limit == 300
    assert async_ingest_document.time_limit == 330

def test_agent_task_limits():
    assert async_run_agent.soft_time_limit == 75
    assert async_run_agent.time_limit == 85

def test_no_global_time_limit():
    assert not celery_app.conf.task_soft_time_limit
    assert not celery_app.conf.task_time_limit
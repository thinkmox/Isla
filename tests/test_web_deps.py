"""e4-deps：Web 依赖冒烟（fastapi / uvicorn / websockets / httpx + TestClient）。

纯导入与实例化冒烟，不起端口、不发请求。
"""
from __future__ import annotations


def test_web_packages_importable():
    import fastapi
    import httpx
    import uvicorn
    import websockets

    assert fastapi.__version__
    assert uvicorn.__version__
    assert websockets.__version__
    assert httpx.__version__


def test_fastapp_instantiable():
    import fastapi

    app = fastapi.FastAPI()
    assert app is not None


def test_testclient_instantiable_on_empty_app():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    client = TestClient(FastAPI())
    assert client is not None

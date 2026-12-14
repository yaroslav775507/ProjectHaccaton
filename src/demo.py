"""Fixture → HTTP API → model → local receiving stub. No external traffic."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import httpx
from fastapi.testclient import TestClient
from src.common import ROOT, read_json
from src.infer import Engine
from src.service.app import create_app
from src.transport import deliver


def demo(variant=None):
    data = read_json(ROOT/"fixtures/ready.json")
    received = []
    def receive(req):
        body = json.loads(req.content)
        assert req.headers["Idempotency-Key"] == body["items"][0]["processingId"]
        received.append(body)
        return httpx.Response(200,json={"accepted":True})
    with TemporaryDirectory() as tmp:
        engine = Engine(Path(tmp)/"demo.db",clock=lambda:data["generatedAt"],variant=variant)
        with TestClient(create_app(engine)) as api, httpx.Client(
                transport=httpx.MockTransport(receive),base_url="https://receiver.invalid") as mock:
            assert api.get("/ready").status_code == 200
            first = api.post("/v1/direction",json=data).json()
            second = api.post("/v1/direction",json=data).json()
            sent = deliver(mock,first)
            duplicates = deliver(mock,second)
            assert sent==1 and duplicates==0
            assert second["items"][0]["reason"]=="DUPLICATE"
            assert received==[first] and first["items"][0]["price"]==data["items"][0]["features"][-1][4]
            return first


if __name__=="__main__":
    print(json.dumps(demo(),indent=2))

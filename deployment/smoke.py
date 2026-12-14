"""Loopback smoke test. Send a synthetic, newly timestamped window over real HTTP."""
from pathlib import Path
from tempfile import TemporaryDirectory
import socket
import threading
import time
import httpx
import uvicorn
from src.common import ROOT, STEP, read_json
from src.service.app import create_app
from src.infer import Engine, now_ms


def main():
    with socket.socket() as sock, TemporaryDirectory() as tmp:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
        api=create_app(Engine(Path(tmp)/"smoke.sqlite"))
        server=uvicorn.Server(uvicorn.Config(api,log_level="warning"))
        thread=threading.Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(.05)
            with httpx.Client(base_url=f"http://127.0.0.1:{port}",trust_env=False) as client:
                for route in ["/health","/ready"]:
                    r=client.get(route)
                    r.raise_for_status()
                    print(route,r.json())
                body=read_json(ROOT/"fixtures/ready.json")
                stale=client.post("/v1/direction",json=body).json()["items"][0]
                assert stale["reason"]=="STALE"
                body["generatedAt"]=now_ms()
                end=(body["generatedAt"]//STEP-1)*STEP
                # These times describe only this generated fixture, never a partial API response.
                times=list(range(end-63*STEP,end+STEP,STEP))
                body["items"][0].update(pointTimestamps=times,windowStartTimestamp=times[0],windowEndTimestamp=end)
                out=client.post("/v1/direction",json=body).json()["items"][0]
                duplicate=client.post("/v1/direction",json=body).json()["items"][0]
                assert out["status"]=="OK" and duplicate["reason"]=="DUPLICATE"
                print("/v1/direction",stale["reason"],out["prediction"],duplicate["reason"])
        finally:
            server.should_exit=True
            thread.join(5)


if __name__=="__main__":
    main()

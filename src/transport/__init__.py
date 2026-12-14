"""Dry-run transport to an injected mock. Production protocol is intentionally unspecified."""
import time
import httpx


def deliver(client, envelope, sleep=time.sleep):
    ok = [item for item in envelope["items"] if item["status"]=="OK"]
    for item in ok:
        body = {**envelope,"items":[item]}
        for attempt in range(3):
            try:
                response = client.post("/mock/direction", json=body, timeout=2,
                                       headers={"Idempotency-Key":item["processingId"]})
                if response.status_code < 500 or attempt==2:
                    response.raise_for_status()
                    break
            except httpx.TransportError:
                if attempt==2:
                    raise
            sleep(0.1*2**attempt)
    return len(ok)

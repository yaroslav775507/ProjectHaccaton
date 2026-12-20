"""Read-only client for the authenticated MarketScreener feature-window API."""
import json
import os
import time

import httpx

from src.common import L, ROOT
from src.window_contract import CONTRACT

URL = "https://ms.2eng.ru/api/ml/ds/feature-windows"
AUTH_FILE = ROOT / ".venv" / ".env"
USER_KEY = "MS_API_USERNAME"
PASSWORD_KEY = "MS_API_PASSWORD"
MAX_RESPONSE = 16 * 1024 * 1024


class SourceError(Exception):
    """Only stable codes and HTTP statuses leave the transport boundary."""

    def __init__(self, code, status=None):
        super().__init__(code)
        self.code = code
        self.status = status


def _auth():
    # Environment overrides must include both values. Never combine unrelated pairs.
    pair = {k: os.environ[k] for k in (USER_KEY, PASSWORD_KEY) if k in os.environ}
    if not pair:
        try:
            if AUTH_FILE.is_symlink() or (
                os.name == "posix" and AUTH_FILE.stat().st_mode & 0o077
            ):
                raise SourceError("UNSAFE_CREDENTIAL_FILE")
            for line in AUTH_FILE.read_text(encoding="utf-8").splitlines():
                key, sep, value = line.partition("=")
                if sep and key in (USER_KEY, PASSWORD_KEY):
                    pair[key] = value
        except (OSError, UnicodeError):
            raise SourceError("CREDENTIALS_UNAVAILABLE") from None
    user = pair.get(USER_KEY, "")
    password = pair.get(PASSWORD_KEY, "")
    if not user or not password or ":" in user or any(c in user + password for c in "\x00\r\n"):
        raise SourceError("CREDENTIALS_UNAVAILABLE")
    return httpx.BasicAuth(user, password)


def _decode(response):
    if response.status_code != 200:
        code = "SOURCE_AUTH_FAILED" if response.status_code in (401, 403) else "SOURCE_HTTP_ERROR"
        raise SourceError(code, response.status_code)
    if response.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        raise SourceError("SOURCE_NOT_JSON")
    body = bytearray()
    for chunk in response.iter_bytes(chunk_size=65536):
        if len(body) + len(chunk) > MAX_RESPONSE:
            raise SourceError("SOURCE_TOO_LARGE")
        body.extend(chunk)
    try:
        data = json.loads(body)
    except (ValueError, RecursionError):
        raise SourceError("SOURCE_INVALID_JSON") from None
    if not isinstance(data, dict) or data.get("contractVersion") != CONTRACT:
        raise SourceError("SOURCE_CONTRACT_MISMATCH")
    return data


def fetch_windows(ready_only=False, *, transport=None, sleep=time.sleep):
    """Fetch once. Retry transient errors twice. Never follow a redirect with credentials."""
    params = {"contractVersion": CONTRACT, "lookbackSteps": str(L),
              "readyOnly": "true" if ready_only else "false"}
    auth = _auth()
    with httpx.Client(timeout=httpx.Timeout(12, connect=5), transport=transport,
                      trust_env=False, follow_redirects=False) as client:
        for attempt in range(3):
            try:
                with client.stream("GET", URL, params=params, auth=auth,
                                   headers={"Accept": "application/json"}) as response:
                    return _decode(response)
            except SourceError as exc:
                if exc.status not in (500, 502, 503, 504) or attempt == 2:
                    raise
            except (httpx.NetworkError, httpx.TimeoutException, httpx.RemoteProtocolError):
                if attempt == 2:
                    raise SourceError("SOURCE_UNREACHABLE") from None
            except httpx.HTTPError:
                raise SourceError("SOURCE_PROTOCOL_ERROR") from None
            sleep(0.5 * 2**attempt)

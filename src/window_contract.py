"""MarketScreener's native contract, kept separate from the internal fixture format."""
from datetime import datetime, timezone

from src.common import L, STEP

CONTRACT = "model-window-64x6-v1"
RD_VERSION = "rd-minute-close-v1"


def generated_ms(value):
    """Accept an ISO time with an explicit UTC offset. Never use local wall time."""
    if not isinstance(value, str) or "T" not in value:
        return None
    try:
        dt = datetime.fromisoformat(value)
        if dt.tzinfo is None:
            return None
        delta = dt - datetime(1970, 1, 1, tzinfo=timezone.utc)
        return (delta.days * 86400 + delta.seconds) * 1000 + delta.microseconds // 1000
    except (ValueError, OverflowError):
        return None


def source_window_error(item, generated):
    """Check 64 observed RD publications without synthesizing bar timestamps.

    The server provides one symbol and two bounds per window. It does not expose
    each bar's time. In shadow mode require a READY declaration, exact span and
    a distinct publication in each UTC minute following the corresponding close.
    availableAt is the observation availability time, never a bar timestamp.
    """
    if item.get("reason") is not None:
        return "SOURCE_REPORTED_ISSUE"
    if any(type(item.get(k)) is not int or item[k] != L
           for k in ("pointsCollected", "expectedPoints")):
        return "INCOMPLETE_WINDOW"
    start, end = item.get("windowStartTimestamp"), item.get("windowEndTimestamp")
    if any(type(t) is not int or t < 0 or t % STEP for t in (start, end)):
        return "INVALID_TIMESTAMPS"
    if end - start != (L - 1) * STEP:
        return "GAP_OR_ORDER"
    if "pointSymbols" in item and item["pointSymbols"] != [item["symbol"]] * L:
        return "UNCONFIRMED_SYMBOL"
    if "pointTimestamps" in item:
        bars = item["pointTimestamps"]
        if (not isinstance(bars, list) or len(bars) != L or
                any(type(t) is not int for t in bars) or
                bars[0] != start or bars[-1] != end or
                any(b - a != STEP for a, b in zip(bars, bars[1:]))):
            return "GAP_OR_ORDER"
    events = item.get("rdProvenance")
    if not isinstance(events, list) or len(events) != L:
        return "MISSING_RD_PROVENANCE"
    previous_slot = start // STEP
    for event in events:
        if not isinstance(event, dict) or event.get("observationMode") != "observed":
            return "RD_NOT_OBSERVED"
        if event.get("rdVersion") != RD_VERSION:
            return "RD_VERSION_MISMATCH"
        at = event.get("availableAt")
        if type(at) is not int or at > generated:
            return "RD_NOT_AVAILABLE"
        slot = at // STEP
        if slot != previous_slot + 1:
            return "RD_PUBLICATION_GAP"
        previous_slot = slot
        received, computed = event.get("receivedAt"), event.get("computedAt")
        if received is None and computed is None:
            continue
        if (type(received) is not int or type(computed) is not int or
                received < 0 or not received <= computed <= at):
            return "RD_TIMING_INVALID"
    return None

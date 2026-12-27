#!/usr/bin/env python3
"""Local Ollama client over the streaming HTTP API, without a shell or a pseudo-terminal."""
from __future__ import annotations

import json
import os
import re
import socket
import threading
import time
from collections import deque
from http.client import HTTPConnection, HTTPException, HTTPSConnection
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

def normalize_host(value) -> str:
    """HTTP address of Ollama, written in any of the forms that Ollama accepts in OLLAMA_HOST.

    "127.0.0.1", "0.0.0.0:11434", ":8080" and "http://machine" are valid for Ollama, which completes the
    scheme and the port (11434 without a scheme, otherwise the one of the scheme); urllib needs a full address.
    """
    text = str(value or "").strip().strip("\"'").rstrip("/")
    scheme, separator, rest = text.partition("://")
    if not separator:
        scheme, rest = "http", text
    address, slash, path = rest.partition("/")
    if not address.strip():
        address = "127.0.0.1"
    elif address.count(":") > 1 and not address.startswith("["):
        address = f"[{address}]"  # IPv6 alone
    elif address.startswith(":"):
        address = "127.0.0.1" + address
    if not separator and not re.search(r":\d+$", address):
        address += ":11434"
    return f"{scheme.lower()}://{address}{slash}{path}"


DEFAULT_HOST = normalize_host(os.environ.get("OLLAMA_HOST"))


def same_host(first, second) -> bool:
    """True if two addresses name the same Ollama: this machine has several names, the port stays decisive."""
    def identity(value):
        parts = urlsplit(normalize_host(value))
        name = (parts.hostname or "").rstrip(".")
        if name in ("localhost", "::1", "0.0.0.0", "::") or re.fullmatch(r"127(\.\d+){3}", name):
            name = "127.0.0.1"
        return parts.scheme, name, parts.port or (443 if parts.scheme == "https" else 80), parts.path

    try:
        return identity(first) == identity(second)
    except ValueError:  # unreadable port
        return str(first) == str(second)


class OllamaAPIError(RuntimeError):
    """Error returned by Ollama or by its HTTP endpoint."""


class PullCancelled(OllamaAPIError):
    """Download cancelled at the request of the user."""


class PullStalled(OllamaAPIError):
    """Download stopped automatically: it no longer moved, or hardly."""

    def __init__(self, message, reason=""):
        super().__init__(message)
        self.reason = reason or message


class PullInterrupted(OllamaAPIError):
    """Download cut: connection to Ollama lost, or network failing on the side of Ollama.

    Unlike an unknown or incompatible model, resuming can succeed.
    """

    def __init__(self, message, reason=""):
        super().__init__(message)
        self.reason = reason or message


# Automatic resume (1.24.0). A computer that goes to sleep during a download wakes up with dead
# connections, and the download is then stopped as too slow. Started again, it finishes quickly:
# Ollama keeps the parts already received, and a new download goes on from there with new connections.
RESUME_ATTEMPTS = 3
RESUME_PAUSE_SECONDS = 10.0

# Network errors that Ollama returns in the stream (Go messages): resuming can succeed.
# An unknown model, an Ollama that is too old or MLX weights cannot be resumed.
NETWORK_ERROR = re.compile(
    r"max retries exceeded|connection (?:reset|refused|closed)|i/o timeout|timed? ?out|no such host"
    r"|network is unreachable|temporary failure|tls handshake|unexpected eof|\beof\b|broken pipe"
    r"|dial tcp|context deadline exceeded|server misbehaving|stalled",
    re.I)


def one_line(text) -> str:
    """Message of Ollama on one line (the one of a 412 spreads over several)."""
    return " ".join(str(text).split())


def explain_pull_error(message) -> str:
    """What a download error means and what can be done about it, or ""."""
    lower = str(message).casefold()
    if "mlx" in lower:
        return ("Variant in MLX format, which only Ollama on a Mac with an Apple chip can run: "
                "it cannot work on this computer.")
    if "newer version" in lower or "requires ollama version" in lower or re.search(r"\b412\b", lower):
        return ("Ollama is too old for this model: update Ollama "
                "(see https://ollama.com/download/linux), then start the download again.")
    if "no space left" in lower:
        return "The disk that holds the Ollama models is full: free some space, then start the download again."
    return ""


# Automatic stop of a download (1.8.0). A download can crawl for hours at a few dozen kB/s without any
# network timeout: Ollama restarts the blocked parts by itself and keeps sending events.
STALL_SECONDS = 180.0            # no data received for 3 min
SLOW_WINDOW_SECONDS = 300.0      # sliding window of 5 min…
SLOW_MIN_BYTES = 30_000_000      # … during which at least 30 MB must arrive (≈ 100 kB/s)


class PullControl:
    """Lets another thread interrupt a download in progress.

    Closing the connection is enough: Ollama then stops the download and keeps the parts already
    received, which a new download of the same model will reuse.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._socket = None
        self.reason = None          # None, "cancelled" or the message of an automatic stop
        self.stopped = threading.Event()

    def attach(self, sock):
        """Socket of the download, kept aside: http.client hands it over to the response
        (HTTP/1.0) and then empties connection.sock."""
        with self._lock:
            self._socket = sock
            stopped = self.stopped.is_set()
        if stopped:
            self._shutdown(sock)

    def cancel(self, reason="cancelled"):
        with self._lock:
            if self.reason is None:
                self.reason = reason
            self.stopped.set()
            sock = self._socket
        self._shutdown(sock)

    @staticmethod
    def _shutdown(sock):
        # shutdown() wakes up a recv() blocked in another thread, which close() does not.
        if sock is None:
            return
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass


def format_rate(bytes_per_second):
    if bytes_per_second >= 1_000_000:
        return f"{bytes_per_second / 1_000_000:.1f} MB/s"
    return f"{bytes_per_second / 1000:.0f} kB/s"


def stall_verdict(now, phase, started_at, last_progress_at, window_gain,
                  stall_seconds=STALL_SECONDS, slow_window=SLOW_WINDOW_SECONDS,
                  slow_min_bytes=SLOW_MIN_BYTES):
    """Reason to stop a download that no longer moves, or None.

    phase: "waiting" (no data yet: manifest), "bytes" (receiving the weights) or "other"
    (verification, writing the manifest: no time limit).
    window_gain: bytes received over the last complete window, or None if the receiving phase has
    lasted for less than a window.
    """
    if phase == "waiting" and now - started_at >= stall_seconds:
        return f"Ollama has not started any download in {stall_seconds / 60:g} min"
    if phase != "bytes":
        return None
    if now - last_progress_at >= stall_seconds:
        return f"no data received for {stall_seconds / 60:g} min"
    if window_gain is not None and window_gain < slow_min_bytes:
        return (f"rate too low: {window_gain / 1e6:.1f} MB in {slow_window / 60:g} min "
                f"(≈ {format_rate(window_gain / slow_window)}, threshold {format_rate(slow_min_bytes / slow_window)})")
    return None


def _message_from_error(exc: HTTPError) -> str:
    try:
        payload = json.loads(exc.read().decode("utf-8", errors="replace"))
        return str(payload.get("error") or payload)
    except Exception:
        return str(exc)


def pull_model(model: str, on_progress=None, host: str = DEFAULT_HOST,
               timeout: float = 600.0, control: PullControl | None = None,
               stall_seconds: float = STALL_SECONDS, slow_window: float = SLOW_WINDOW_SECONDS,
               slow_min_bytes: float = SLOW_MIN_BYTES, poll_seconds: float = 1.0,
               clock=time.monotonic, expected_bytes: float = 0) -> int:
    """Downloads a model and emits each NDJSON event in real time.

    The percentage covers the whole model, often made of several files that Ollama announces one after
    the other: ``expected_bytes``, the size given by the catalogue, accounts for those still to come.

    ``control`` allows cancelling (PullCancelled). A watchdog stops the download (PullStalled) if it
    receives nothing for ``stall_seconds`` or less than ``slow_min_bytes`` in ``slow_window`` seconds.
    ``timeout`` limits each network read (including the verification of a large model).
    """
    control = control or PullControl()
    payload = json.dumps({"model": model, "stream": True}).encode("utf-8")
    parts = urlsplit(host.rstrip("/"))
    connection_class = HTTPSConnection if parts.scheme == "https" else HTTPConnection
    connection = connection_class(parts.hostname or "127.0.0.1", parts.port, timeout=timeout)

    lock = threading.Lock()
    started = clock()
    state = {"phase": "waiting", "last_progress": started, "bytes_since": None,
             "bytes": 0, "per_digest": {}, "totals": {}, "samples": deque([(started, 0)])}
    finished = threading.Event()

    def watchdog():
        while not finished.wait(poll_seconds):
            now = clock()
            with lock:
                state["samples"].append((now, state["bytes"]))
                while len(state["samples"]) > 1 and state["samples"][1][0] <= now - slow_window:
                    state["samples"].popleft()
                gain = None
                oldest_time, oldest_bytes = state["samples"][0]
                since = state["bytes_since"]
                if since is not None and now - since >= slow_window and oldest_time <= now - slow_window:
                    gain = state["bytes"] - oldest_bytes
                verdict = stall_verdict(now, state["phase"], started, state["last_progress"], gain,
                                        stall_seconds, slow_window, slow_min_bytes)
            if verdict:
                control.cancel(verdict)
                return

    guard = threading.Thread(target=watchdog, name=f"pull-watchdog-{model}", daemon=True)
    guard.start()
    events = 0
    succeeded = False
    try:
        if control.stopped.is_set():
            raise PullCancelled("cancelled before the connection")
        connection.connect()
        control.attach(connection.sock)
        connection.request("POST", (parts.path or "") + "/api/pull", body=payload, headers={
            "Content-Type": "application/json", "Accept": "application/x-ndjson"})
        response = connection.getresponse()
        if response.status >= 400:
            body = response.read()
            try:
                detail = str(json.loads(body.decode("utf-8", errors="replace")).get("error") or body)
            except (ValueError, AttributeError):
                detail = body.decode("utf-8", errors="replace")
            raise OllamaAPIError(f"Ollama HTTP {response.status}: {detail}")
        for raw in iter(response.readline, b""):
            if control.stopped.is_set():
                break
            if not raw.strip():
                continue
            try:
                event = json.loads(raw.decode("utf-8", errors="replace"))
            except json.JSONDecodeError as exc:
                raise OllamaAPIError(f"Invalid streaming response for {model}: {exc}") from exc
            events += 1
            if event.get("error"):
                detail = one_line(event["error"])
                if NETWORK_ERROR.search(detail):
                    raise PullInterrupted(f"Download of {model} interrupted: {detail}", detail)
                raise OllamaAPIError(detail)
            status = str(event.get("status") or "Progress")
            total = event.get("total")
            completed = event.get("completed")
            now = clock()
            rate, percent = "", None
            with lock:
                if isinstance(total, (int, float)) and total > 0 and isinstance(completed, (int, float)):
                    key = str(event.get("digest") or status)
                    previous = state["per_digest"].get(key)
                    state["totals"][key] = total
                    if state["phase"] != "bytes":
                        state["phase"] = "bytes"
                        state["last_progress"] = now
                        if state["bytes_since"] is None:
                            state["bytes_since"] = now
                    if previous is None or completed > previous:
                        state["per_digest"][key] = completed
                        # A digest seen for the first time is only a starting point: when a download
                        # resumes, Ollama announces at once the bytes already received, which are not
                        # part of the rate (the first event of a new download is 0).
                        state["bytes"] += completed - previous if previous is not None else 0
                        state["last_progress"] = now
                    percent = max(0.0, min(100.0, 100.0 * sum(state["per_digest"].values())
                                           / max(sum(state["totals"].values()), expected_bytes)))
                    window = [sample for sample in state["samples"] if sample[0] >= now - 10]
                    if window and now - window[0][0] >= 1:
                        rate = format_rate(max(0, state["bytes"] - window[0][1]) / (now - window[0][0]))
                elif status.casefold() != "pulling manifest":
                    state["phase"] = "other"
            if percent is not None:
                line = f"{model} — {status} — {percent:.1f}%" + (f" — {rate}" if rate else "")
            else:
                line = f"{model} — {status}"
            if on_progress:
                on_progress(line)
            if status.casefold() == "success":
                succeeded = True
    except OllamaAPIError:
        if control.reason is None:
            raise
    except (OSError, HTTPException) as exc:
        if control.reason is None:
            if isinstance(exc, (TimeoutError, socket.timeout)):
                raise PullInterrupted(f"Ollama sent nothing for {timeout:g} s for {model}.",
                                      f"Ollama silent for {timeout:g} s") from exc
            raise PullInterrupted(f"Cannot connect to Ollama: {exc}", "connection to Ollama lost") from exc
    finally:
        finished.set()
        connection.close()
    if succeeded:
        return events  # a cancellation that arrives after the confirmation uninstalls nothing
    if control.reason == "cancelled":
        raise PullCancelled(f"Download of {model} cancelled; Ollama keeps the parts already received "
                            "and a new download will go on from there.")
    if control.reason:
        raise PullStalled(f"Download of {model} stopped automatically: {control.reason}. Ollama keeps the parts "
                          "already received; a new download will go on from there.",
                          control.reason)
    raise PullInterrupted(f"The download stream of {model} ended without a success confirmation.",
                          "stream cut before the end")


def pull_resuming(model: str, on_progress=None, host: str = DEFAULT_HOST, *, new_control=PullControl,
                  on_resume=None, resumes: int = RESUME_ATTEMPTS, pause: float = RESUME_PAUSE_SECONDS,
                  pull=None, **options) -> int:
    """pull_model, resumed automatically when it stalls or when the connection drops.

    ``new_control()`` provides the PullControl of each attempt: the caller keeps it to be able to
    cancel, including during the pause before a resume (PullCancelled).
    ``on_resume(number, resumes, reason)`` is called before each resume. After ``resumes``
    unsuccessful resumes, the last error is raised, with their number.
    An error that resuming would not solve (unknown or incompatible model…) is raised at once.
    """
    pull = pull or pull_model
    control = new_control()
    attempt = 0
    while True:
        try:
            return pull(model, on_progress=on_progress, host=host, control=control, **options)
        except (PullStalled, PullInterrupted) as exc:
            if attempt >= resumes:
                if attempt:
                    raise type(exc)(f"{exc} ({attempt} automatic resumption{'s' if attempt > 1 else ''}"
                                    f" without success.)", exc.reason) from exc
                raise
            attempt += 1
            if on_resume:
                on_resume(attempt, resumes, exc.reason)
            control = new_control()
            if control.stopped.wait(pause):
                raise PullCancelled(f"Download of {model} cancelled before it resumed; Ollama keeps the parts "
                                    "already received and a new download will go on from there.") from exc


def delete_model(model: str, host: str = DEFAULT_HOST, timeout: float = 30.0) -> None:
    """Deletes the weights of a model through DELETE /api/delete."""
    payload = json.dumps({"model": model}).encode("utf-8")
    request = Request(
        host.rstrip("/") + "/api/delete",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="DELETE",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            raw = response.read()
            if raw.strip():
                result = json.loads(raw.decode("utf-8", errors="replace"))
                if result.get("error"):
                    raise OllamaAPIError(str(result["error"]))
    except HTTPError as exc:
        raise OllamaAPIError(f"Ollama HTTP {exc.code}: {_message_from_error(exc)}") from exc
    except URLError as exc:
        raise OllamaAPIError(f"Cannot connect to Ollama: {exc.reason}") from exc
    except TimeoutError as exc:
        raise OllamaAPIError(f"Ollama did not confirm the deletion of {model} within {timeout:g} s") from exc
    except ValueError as exc:
        raise OllamaAPIError(f"Unreadable answer from Ollama when deleting {model}: {exc}") from exc

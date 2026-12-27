"""Minimal synchronous client for ComfyUI's HTTP API and WebSocket event stream.

Endpoints used: ``/system_stats``, ``/object_info[/<node>]``, ``/upload/image``,
``/prompt``, ``/history/{id}``, ``/view`` and ``ws?clientId=...``.
"""
from __future__ import annotations

import json
import os
import time
import uuid
from typing import Callable, List, Optional

import requests

from ..util import get_logger

try:
    import websocket  # websocket-client
except ImportError:  # pragma: no cover
    websocket = None


class ComfyUIError(RuntimeError):
    pass


class ComfyUIConnectionError(ComfyUIError):
    pass


class PromptValidationError(ComfyUIError):
    def __init__(self, message: str, node_errors: Optional[dict] = None):
        super().__init__(message)
        self.node_errors = node_errors or {}


class ExecutionError(ComfyUIError):
    pass


class PromptTimeout(ComfyUIError):
    pass


def _websocket_url(http_url: str) -> str:
    if http_url.startswith("https://"):
        return "wss://" + http_url[len("https://"):]
    if http_url.startswith("http://"):
        return "ws://" + http_url[len("http://"):]
    return "ws://" + http_url


class ComfyClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8188", timeout: float = 30.0, client_id: Optional[str] = None,
                 trust_env: Optional[bool] = None):
        self.base_url = base_url.rstrip("/")
        if not self.base_url.startswith(("http://", "https://")):
            self.base_url = "http://" + self.base_url
        self.timeout = timeout
        self.client_id = client_id or str(uuid.uuid4())
        self.session = requests.Session()
        self.host = requests.utils.urlparse(self.base_url).hostname or ""
        # Loopback servers must not be routed through a system HTTP proxy (http_proxy env); remote hosts may need it.
        if trust_env is None:
            trust_env = os.environ.get("EMISSIVE_TRUST_ENV", "").lower() in ("1", "true", "yes") or self.host not in ("127.0.0.1", "localhost", "::1")
        self.session.trust_env = trust_env
        if not trust_env:
            self.session.proxies = {"http": None, "https": None}

    # ------------------------------------------------------------------ basic
    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    def system_stats(self) -> dict:
        return self._get_json("system_stats")

    def queue(self) -> dict:
        return self._get_json("queue")

    def object_info(self, node_class: Optional[str] = None) -> dict:
        """Return ``/object_info`` (all nodes) or for a single node class."""
        return self._get_json(f"object_info/{node_class}" if node_class else "object_info")

    def _get_json(self, path: str, **kwargs) -> dict:
        try:
            r = self.session.get(self._url(path), timeout=self.timeout, **kwargs)
        except requests.RequestException as exc:
            raise ComfyUIConnectionError(f"Cannot reach ComfyUI at {self.base_url}: {exc}") from exc
        if r.status_code != 200:
            raise ComfyUIError(f"GET /{path} -> HTTP {r.status_code}: {r.text[:500]}")
        return r.json()

    def ping(self) -> dict:
        """Raise if the server is unreachable; return system stats."""
        return self.system_stats()

    # ---------------------------------------------------------------- upload
    def upload_image(self, path: str, subfolder: str = "") -> str:
        """Upload an image to ComfyUI's input directory. Returns the LoadImage ``image`` value."""
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        name = os.path.basename(path)
        # ComfyUI keeps the file name; make it unique to avoid clobbering other jobs.
        stem, ext = os.path.splitext(name)
        unique = f"{stem[:60]}-{uuid.uuid4().hex[:8]}{ext}"
        data = {"overwrite": "true", "type": "input"}
        if subfolder:
            data["subfolder"] = subfolder
        with open(path, "rb") as fh:
            try:
                r = self.session.post(self._url("upload/image"), files={"image": (unique, fh, "image/png")}, data=data,
                                      timeout=max(self.timeout, 120))
            except requests.RequestException as exc:
                raise ComfyUIConnectionError(f"Upload failed: {exc}") from exc
        if r.status_code != 200:
            raise ComfyUIError(f"Upload failed: HTTP {r.status_code} {r.text[:300]}")
        js = r.json()
        sub = js.get("subfolder", "")
        return f"{sub}/{js['name']}" if sub else js["name"]

    # ----------------------------------------------------------------- queue
    def queue_prompt(self, graph: dict) -> str:
        payload = {"prompt": graph, "client_id": self.client_id}
        try:
            r = self.session.post(self._url("prompt"), json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise ComfyUIConnectionError(f"POST /prompt failed: {exc}") from exc
        if r.status_code != 200:
            try:
                js = r.json()
            except ValueError:
                js = {}
            raise PromptValidationError(js.get("error", {}).get("message", r.text[:1000]), js.get("node_errors"))
        return r.json()["prompt_id"]

    def history(self, prompt_id: str) -> Optional[dict]:
        js = self._get_json(f"history/{prompt_id}")
        return js.get(prompt_id)

    def interrupt(self) -> None:
        self.session.post(self._url("interrupt"), timeout=self.timeout)

    # -------------------------------------------------------------- progress
    def wait_for_prompt(self, prompt_id: str, timeout: float = 3600.0,
                        on_progress: Optional[Callable[[int, int, Optional[str]], None]] = None,
                        poll_interval: float = 2.0) -> dict:
        """Block until the prompt finishes. Prefers the WebSocket stream, falls back to polling."""
        if websocket is not None:
            try:
                return self._wait_websocket(prompt_id, timeout, on_progress)
            except ComfyUIConnectionError as exc:
                get_logger().warning(f"WebSocket unavailable ({exc}); falling back to history polling")
        return self._wait_polling(prompt_id, timeout, on_progress, poll_interval)

    def _wait_websocket(self, prompt_id: str, timeout: float, on_progress) -> dict:
        url = f"{_websocket_url(self.base_url)}/ws?clientId={self.client_id}"
        try:
            ws = websocket.create_connection(url, timeout=min(self.timeout, 60), http_no_proxy=[self.host])
        except Exception as exc:
            raise ComfyUIConnectionError(str(exc)) from exc
        deadline = time.time() + timeout
        last_poll = time.time()
        try:
            while True:
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise PromptTimeout(f"Prompt {prompt_id} did not finish within {timeout:.0f}s")
                ws.settimeout(max(0.1, min(remaining, 10.0)))
                try:
                    raw = ws.recv()
                except websocket.WebSocketConnectionClosedException as exc:
                    raise ComfyUIConnectionError(f"WebSocket closed by server: {exc}") from exc
                except websocket.WebSocketTimeoutException:
                    # Keep-alive: verify the server still knows about the prompt.
                    if time.time() - last_poll > 30:
                        hist = self.history(prompt_id)
                        if hist and hist.get("status", {}).get("completed", False):
                            return hist
                        last_poll = time.time()
                    continue
                if not raw:
                    continue
                try:
                    msg = json.loads(raw)
                except ValueError:
                    continue
                mtype = msg.get("type")
                data = msg.get("data", {})
                pid = data.get("prompt_id")
                if mtype == "progress" and pid == prompt_id and on_progress:
                    on_progress(int(data.get("value", 0)), int(data.get("max", 0)), data.get("node"))
                elif mtype == "executing" and pid == prompt_id:
                    if data.get("node") is None:  # completion signal
                        break
                    if on_progress:
                        on_progress(-1, -1, data.get("node"))
                elif mtype == "execution_error" and (pid == prompt_id or pid is None):
                    raise ExecutionError(f"Execution failed in node {data.get('node_id')} ({data.get('node_type')}): "
                                         f"{data.get('exception_message')}")
                elif mtype == "execution_success" and pid == prompt_id:
                    break
                elif mtype == "execution_interrupted":
                    raise ExecutionError("Execution was interrupted")
        finally:
            ws.close()
        hist = self.history(prompt_id)
        if not hist:
            # History may lag a moment behind the event stream.
            for _ in range(10):
                time.sleep(0.5)
                hist = self.history(prompt_id)
                if hist:
                    break
        return hist or {}

    def _wait_polling(self, prompt_id: str, timeout: float, on_progress, poll_interval: float) -> dict:
        deadline = time.time() + timeout
        while time.time() < deadline:
            hist = self.history(prompt_id)
            if hist:
                status = hist.get("status", {})
                if status.get("status_str") == "error":
                    msgs = [m for m in status.get("messages", []) if m and m[0] == "execution_error"]
                    detail = msgs[0][1].get("exception_message") if msgs else status
                    raise ExecutionError(f"Execution failed: {detail}")
                return hist
            time.sleep(poll_interval)
        raise PromptTimeout(f"Prompt {prompt_id} did not finish within {timeout:.0f}s")

    # ---------------------------------------------------------------- output
    @staticmethod
    def output_images(history_entry: dict) -> List[dict]:
        """Flatten the ``outputs`` of a history entry into a list of image descriptors."""
        images = []
        for node_id, out in (history_entry.get("outputs") or {}).items():
            for img in out.get("images", []):
                rec = dict(img)
                rec["node_id"] = node_id
                images.append(rec)
        return images

    def view_url(self, filename: str, subfolder: str = "", kind: str = "output") -> str:
        return self._url(f"view?filename={requests.utils.quote(filename)}&subfolder={requests.utils.quote(subfolder)}&type={kind}")

    def download(self, filename: str, subfolder: str = "", kind: str = "output", dest: Optional[str] = None) -> bytes:
        try:
            r = self.session.get(self.view_url(filename, subfolder, kind), timeout=max(self.timeout, 120))
        except requests.RequestException as exc:
            raise ComfyUIConnectionError(f"Download failed: {exc}") from exc
        if r.status_code != 200:
            raise ComfyUIError(f"Download {filename} failed: HTTP {r.status_code}")
        if dest:
            os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
            with open(dest, "wb") as fh:
                fh.write(r.content)
        return r.content

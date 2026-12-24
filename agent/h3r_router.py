"""Restricted control of the Hermes-managed loopback llama.cpp router."""
import http.client
import json
import os
from pathlib import Path
import time
import threading
from urllib.parse import urlencode

import h3r_llm


class HandoffError(RuntimeError):
    pass


def managed(port):
    if not port:
        return None
    for home in h3r_llm.managed_homes():
        path = Path(home) / 'runtimes' / 'llamacpp' / 'server.json'
        try:
            state = json.loads(path.read_text(encoding='utf-8-sig'))
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            raise HandoffError('Cannot read Hermes runtime state') from None
        if not isinstance(state, dict):
            raise HandoffError('Invalid Hermes runtime state')
        if state.get('base_url') != f'http://127.0.0.1:{port}/v1' or not state.get('api_key'):
            continue
        return Router(path, port, state.get('pid'), state.get('create_time'))
    return None


class Router:
    def __init__(self, path, port, pid, created):
        self.path, self.port, self.pid, self.created = path, port, pid, created

    def __call__(self, route, body=None):
        import psutil
        if not ((route == '/models' or route.startswith('/slots?model=')) and body is None
                or route == '/models/unload' and isinstance(body, dict) and set(body) == {'model'}):
            raise HandoffError('Unexpected router operation')
        # Direct connection: no system proxies, redirects or shared auth headers.
        conn = http.client.HTTPConnection('127.0.0.1', self.port, timeout=60 if body else 10)
        try:
            conn.connect()
            proc = psutil.Process(self.pid)
            state = json.loads(self.path.read_text(encoding='utf-8-sig'))
            if not (self.pid and proc.create_time() == self.created == state.get('create_time')
                    and state.get('pid') == self.pid and state.get('base_url') == f'http://127.0.0.1:{self.port}/v1'
                    and proc.name().lower() in ('llama-server', 'llama-server.exe')
                    and os.path.normcase(proc.exe()) == os.path.normcase(state['executable'])
                    and any(c.status == psutil.CONN_ESTABLISHED and c.laddr == conn.sock.getpeername()
                            and c.raddr == conn.sock.getsockname()
                            for c in proc.net_connections('tcp'))):
                raise HandoffError('Hermes router identity changed')
            key = state['api_key']
            if not isinstance(key, str) or not key.isascii() or not key.isprintable() or not key.strip():
                raise HandoffError('Invalid router credential')
            conn.request('POST' if body else 'GET', route, json.dumps(body) if body else None,
                         {'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
            response = conn.getresponse()
            if response.status != 200:
                raise HandoffError(f'Hermes router returned HTTP {response.status}')
            if body:
                return None  # verify via /models, not the acknowledgement
            data = json.load(response)
            if route == '/models':
                # Never pass through process arguments, environment or key material.
                return {'data': [{'id': name, 'status': status} for name, status in models(data).items()]}
            return data
        except (OSError, http.client.HTTPException, psutil.Error, ValueError, KeyError, AttributeError, TypeError):
            raise HandoffError('Could not verify or reach Hermes router') from None
        finally:
            conn.close()


def models(data):
    rows = (data.get('data') or data.get('models')) if isinstance(data, dict) else None
    if not isinstance(rows, list) or not rows:
        raise HandoffError('Missing router model list')
    result = {}
    for row in rows:
        name = row.get('id') if isinstance(row, dict) else None
        status = row.get('status') if name else None
        if isinstance(status, dict):
            status = status.get('value')
        if not isinstance(name, str) or not name or name in result or status not in ('loaded', 'unloaded', 'loading', 'unloading'):
            raise HandoffError('Unknown router model state')
        result[name] = status
    return result


_lock = threading.Lock()
_pending = None  # model and GPU baseline survive a timeout or lost acknowledgement


def pause(request, free_gb, timeout=30):
    with _lock:
        return _pause(request, free_gb, timeout)


def _pause(request, free_gb, timeout):
    global _pending
    if request is None:
        if _pending is not None:
            raise HandoffError('Lost router during VRAM verification')
        return None
    states = models(request('/models'))
    active = [name for name, status in states.items() if status != 'unloaded']
    if not active:
        if _pending is None:
            return False
        name, before = _pending
        after = free_gb()
        if name not in states or after is None or not after >= before + 0.5:
            raise HandoffError('Previous VRAM release still unconfirmed; render blocked')
        _pending = None
        return True
    if len(active) != 1 or states[active[0]] != 'loaded':
        raise HandoffError('Router busy or multiple models active; retry when idle')
    name = active[0]
    slots = request('/slots?' + urlencode({'model': name}))
    if not isinstance(slots, list) or not slots or not all(isinstance(s, dict) and s.get('is_processing') is False for s in slots):
        raise HandoffError('Cannot confirm idle chat slots; retry when idle')
    before = free_gb()
    if before is None:
        raise HandoffError('No GPU memory reading before unload')
    _pending = (name, before)
    request('/models/unload', {'model': name})
    deadline = time.monotonic() + timeout
    while True:
        current = models(request('/models'))
        after = free_gb()
        if (current.get(name) == 'unloaded' and set(current.values()) == {'unloaded'}
                and after is not None and after >= before + 0.5):
            _pending = None
            return True
        if time.monotonic() >= deadline:
            raise HandoffError('Router unload or VRAM release not confirmed; render blocked')
        time.sleep(0.5)

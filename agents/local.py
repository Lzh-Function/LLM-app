"""Start or attach a local model and run Codex or DeepSeek Harness against it."""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'codex')]
from agents import dsh

STATE = ROOT / '.runtime/agents'
SEARCH = ROOT / 'agents/search-mcp'
SEARCH_PYTHON = SEARCH / '.venv/bin/python'
INKLING = 'inkling-2-mini-sq-10'
INKLING_PRESET = 'inkling-local-256k'
INKLING_DIR = ROOT / 'models/inkling-2-mini-sq-10/weights'
OPEN = urllib.request.build_opener(urllib.request.ProxyHandler({}))
PROFILES = {'gemma': 'gemma4-26b-a4b', 'qwen-9b': 'qwen3.5-9b',
            'bonsai': 'ternary-bonsai-2-27b-abliterated', 'inkling': INKLING}


def url(port):
    return f'http://127.0.0.1:{port}'


def json_get(port, path):
    try:
        with OPEN.open(url(port) + path, timeout=2) as response:
            return json.load(response)
    except (OSError, ValueError):
        return {}


def find_program(name, fallback, hint):
    program = shutil.which(name)
    if program:
        return program
    if os.access(fallback, os.X_OK):
        return str(fallback)
    raise RuntimeError(hint)


def search_settings():
    if not SEARCH_PYTHON.is_file():
        subprocess.run(['uv', 'sync', '--locked', '--project', str(SEARCH)], check=True)
    return str(SEARCH_PYTHON), [str(SEARCH / 'server.py')]


def codex_command(directory, port, model, context, compact_at, arguments, search):
    catalog = json.loads((ROOT / 'codex/qwen-9b-models.json').read_text())
    entry = catalog['models'][0]
    reference = json.loads(subprocess.check_output(['codex', 'debug', 'models', '--bundled']))
    bundled = next(row for row in reference['models'] if row.get('base_instructions'))
    entry.update({key: bundled[key] for key in ('base_instructions', 'model_messages')})
    entry.update(slug=model, display_name=model, description='Local inference',
                 context_window=context, max_context_window=context,
                 input_modalities=['text', 'image'], supports_image_detail_original=True)
    catalog_path = directory / 'models.json'
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False))
    command, paths = search
    settings = {
        'model': model, 'model_provider': 'llm_local', 'model_catalog_json': str(catalog_path),
        'model_context_window': context, 'model_auto_compact_token_limit': compact_at,
        'model_reasoning_effort': 'medium', 'sandbox_mode': 'workspace-write',
        'sandbox_workspace_write.network_access': True, 'web_search': 'disabled',
        'model_providers.llm_local.name': 'Local LLM',
        'model_providers.llm_local.base_url': url(port) + '/v1',
        'model_providers.llm_local.wire_api': 'responses',
        'model_providers.llm_local.requires_openai_auth': False,
        'model_providers.llm_local.supports_websockets': False,
        'model_providers.llm_local.stream_idle_timeout_ms': 1800000,
        'model_providers.llm_local.capabilities.remote_compaction': 'unsupported',
        'features.apps': False,
        'mcp_servers.local_web_search.command': command, 'mcp_servers.local_web_search.args': paths,
        'mcp_servers.local_web_search.startup_timeout_sec': 30,
        'mcp_servers.local_web_search.tool_timeout_sec': 60,
    }
    args = ['codex', '--no-daemon']
    for key, value in settings.items():
        args += ['-c', key + '=' + json.dumps(value, ensure_ascii=False)]
    return args + arguments


def dsh_command(directory, port, model, context, max_output, compact_at, arguments, search):
    executable = dsh.executable()
    command, paths = search
    headless = arguments[:1] == ['headless']
    mcp = {'id': 'mcp-manager', 'name': '@deepseek-ai/dsh-mcp-manager',
           'config': {'servers': {'local_web_search': {
               'transport': 'stdio', 'command': command, 'args': paths, 'enabled': True,
           }}}}
    patch = [
        {'id': 'llm-pi-ai', 'config': {'providers': {'llm-local': {
            'displayName': 'Local LLM', 'baseURL': url(port) + '/v1', 'api': 'openai-completions',
            'apiKeyEnv': 'LLM_LOCAL_DSH_KEY',
            'compat': {'supportsDeveloperRole': False, 'maxTokensField': 'max_tokens',
                       'supportsStore': False},
            'models': [{'id': model, 'name': model, 'contextWindow': context, 'maxTokens': max_output,
                        'input': ['text', 'image'],
                        'reasoningEfforts': {'off': 'none', 'low': 'low', 'medium': 'medium', 'high': 'high'}}],
        }}}},
        {'id': 'agent-default-model', 'config': {'provider': 'llm-local', 'model': model,
                                                 'reasoningEffort': 'off'}},
        {'id': 'compaction-basic', 'config': {
            'thresholdRatio': compact_at / context,
            'headroomTokens': min(16384, context // 8, context - compact_at - max_output),
            'retainTokens': min(16384, compact_at // 3), 'maxTokens': min(8192, max_output),
        }},
        {'insert': [mcp]} if headless else mcp,
    ]
    overlay = directory / 'dsh.yml'
    overlay.write_text(json.dumps(patch, ensure_ascii=False))
    env = dict(os.environ, DSH_HOME=str(dsh.RUNTIME / 'local' / model), DSH_TELEMETRY_DISABLED='1', LLM_LOCAL_DSH_KEY='local')
    if headless:
        return [executable, 'headless', '--patch', str(overlay), *arguments[1:]], env
    return [executable, 'web', '--patch', str(overlay), '--no-open', '--port', '3082', *arguments], env


@contextlib.contextmanager
def responses_port(port, max_output, native):
    """Provide a client-specific Responses endpoint with its configured output budget."""

    class Handler(BaseHTTPRequestHandler):
        def forward(self, path, body=None):
            req = urllib.request.Request(url(port) + path, data=body,
                                         headers={'Content-Type': 'application/json'})
            try:
                try:
                    upstream = OPEN.open(req, timeout=1800)
                except urllib.error.HTTPError as exc:
                    upstream = exc
                with upstream:
                    self.send_response(upstream.code)
                    self.send_header('Content-Type', upstream.headers.get('Content-Type', 'application/json'))
                    self.end_headers()
                    while chunk := upstream.read1(65536):
                        self.wfile.write(chunk)
            except OSError:
                self.close_connection = True

        def do_GET(self):
            if self.path not in ('/health', '/v1/models'):
                self.send_error(404)
                return
            self.forward(self.path)

        def do_POST(self):
            if self.path != '/v1/responses':
                self.send_error(404)
                return
            try:
                request = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))))
                cap = request.get('max_output_tokens')
                if cap is None or type(cap) is int:
                    request['max_output_tokens'] = min(cap, max_output) if cap and cap > 0 else max_output
            except (ValueError, AttributeError):
                self.send_error(400)
                return
            self.forward(self.path, json.dumps(request).encode())

        def log_message(self, *_):
            pass

    handler = Handler
    if not native:
        from llama_responses import make_handler
        handler = make_handler(url(port), max_output)
    with ThreadingHTTPServer(('127.0.0.1', 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def model_context(model, port, native):
    ids = {row.get('id') for row in json_get(port, '/v1/models').get('data', [])}
    if model not in ids:
        return None
    if native:
        info = json_get(port, '/health')
        if not info.get('images'):
            raise RuntimeError(f'Inkling at {url(port)} is running without vision. Stop its Strata preset and retry.')
        return info.get('max_context')
    props = json_get(port, '/props')
    if props.get('modalities', {}).get('vision') is False:
        raise RuntimeError(f'Model at {url(port)} is running without images.')
    return props.get('default_generation_settings', {}).get('n_ctx')


def start_inkling(port, context):
    strata = find_program('strata', Path.home() / '.local/bin/strata', 'Install Strata Terminal v0.2.21 or newer.')
    missing = [name for name in ('Inkling-2-Mini-SQ-10-abliterated.strata', 'Inkling-2-Mini-Vision.strata')
               if not (INKLING_DIR / name).is_file()]
    if missing:
        subprocess.run(['hf', 'download', 'SC117/Inkling-2-Mini-abliterated-Strata', *missing,
                        '--revision', 'ae324ac3676b97a3f67b475ffc2534c7521ff7c4',
                        '--local-dir', str(INKLING_DIR)], check=True)
    with (ROOT / 'irodori-tts/gpu.lock').open('a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another local model owns the GPU. Stop it before starting Inkling.') from exc
        subprocess.run([strata, 'launch', '--family', 'inkling-2-mini', '--model', 'SQ-10', '--model-path',
                        str(INKLING_DIR / 'Inkling-2-Mini-SQ-10-abliterated.strata'), '--context', str(context),
                        '--parallel', '1', '--vision', 'on', '--access', 'local', '--port', str(port),
                        '--save-preset', INKLING_PRESET, '--yes', '--no-tui'], check=True, stdout=sys.stderr)


def stop_process(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=45)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run_client(command, env=None):
    process = subprocess.Popen(command, env=env)
    try:
        return process.wait()
    finally:
        stop_process(process)


def ready(process, model, backend, responses):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'Model server exited with status {process.returncode}')
        context = model_context(model, backend, False)
        if context and json_get(responses, '/health').get('status') == 'ok':
            return context
        time.sleep(0.5)
    raise RuntimeError('Model startup timed out')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', help='qwen-9b, gemma, bonsai, inkling, or the full model ID')
    parser.add_argument('client', choices=('start', 'codex', 'dsh'))
    parser.add_argument('--context', type=int)
    parser.add_argument('--max-output', type=int)
    parser.add_argument('--compact-at', type=int)
    parser.add_argument('--port', type=int, help='Model API port (Responses adapter port for GGUF)')
    parser.add_argument('--backend-port', type=int, help='Chat Completions port for GGUF')
    own, separator, extra = sys.argv[1:], '--', []
    if separator in own:
        index = own.index(separator)
        own, extra = own[:index], own[index + 1:]
    args = parser.parse_args(own)
    profile = args.model if args.model in PROFILES else next((key for key, model in PROFILES.items()
                                                               if args.model == model), None)
    if profile is None:
        parser.error('unknown local model')
    if args.client == 'start' and extra:
        parser.error('client arguments require codex or dsh')
    model = PROFILES[profile]
    native = profile == 'inkling'
    settings = {'port': 8080, 'backend_port': 8080, 'max_context_window': 262144}
    if not native:
        settings = json.loads((ROOT / f'codex/{profile}-runtime.json').read_text())
    if native and args.backend_port is not None:
        parser.error('Inkling uses one model API port')
    port = settings['port'] if args.port is None else args.port
    backend = (port if native else settings['backend_port']) if args.backend_port is None else args.backend_port
    context = settings['max_context_window'] if args.context is None else args.context
    if not (1 <= port <= 65535 and 1 <= backend <= 65535) or (not native and port == backend):
        parser.error('invalid or repeated port')
    if not 16384 <= context <= settings['max_context_window'] or native and context % 1024:
        parser.error('context must be between 16384 and the model maximum (Inkling uses multiples of 1024)')
    with contextlib.ExitStack() as cleanup:
        running = model_context(model, backend, native)
        if running:
            if args.context is not None and args.context != running:
                raise RuntimeError(f'Model already running with {running} tokens. Stop it before changing the context.')
            context = running
        max_output = min(65536, context // 4) if args.max_output is None else args.max_output
        compact_at = context * 3 // 4 if args.compact_at is None else args.compact_at
        if not (1 <= max_output and 4096 <= compact_at and compact_at + max_output <= context):
            parser.error('compaction threshold plus maximum output must fit within the context')
        if args.client == 'codex' and shutil.which('codex') is None:
            raise RuntimeError('Codex CLI is required')
        search = search_settings() if args.client != 'start' else None
        if not running:
            if native:
                from llama_server import unload_chat
                unload_chat()
                start_inkling(port, context)
                if model_context(model, backend, native) != context:
                    raise RuntimeError('Inkling did not start with the requested context')
            else:
                if json_get(8080, '/health').get('model') == INKLING:
                    raise RuntimeError('Inkling owns the GPU. Stop it with strata launch --stop --preset inkling-local-256k.')
                command = [sys.executable, '-B', str(ROOT / 'codex/llama_server.py'), profile,
                           '--port', str(port), '--backend-port', str(backend), '--context', str(context),
                           '--max-output', str(max_output), '--fit-agent']
                if args.client == 'start':
                    os.execv(command[0], command)
                process = subprocess.Popen(command, start_new_session=True, stdout=sys.stderr)
                cleanup.callback(stop_process, process)
                ready(process, model, backend, port)
        print(f'{model}: {url(backend)}/v1 · context {context} · output {max_output} · compact {compact_at}',
              file=sys.stderr, flush=True)
        if args.client == 'start':
            return 0
        STATE.mkdir(parents=True, exist_ok=True, mode=0o700)
        directory = Path(cleanup.enter_context(tempfile.TemporaryDirectory(prefix='launch-', dir=STATE)))
        if args.client == 'codex':
            port = cleanup.enter_context(responses_port(backend, max_output, native))
            return run_client(codex_command(directory, port, model, context, compact_at, extra, search))
        command, env = dsh_command(directory, backend, model, context, max_output, compact_at, extra, search)
        return run_client(command, env)


def interrupted(*_):
    raise KeyboardInterrupt


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        sys.exit(str(exc))

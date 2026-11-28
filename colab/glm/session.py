"""A100 Colab/GLM-5.3 lifecycle and local Codex client. No third party dependencies."""
from __future__ import annotations

import argparse
import codecs
import contextlib
import fcntl
import importlib.util
import json
import os
import select
import selectors
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LLM_COMMAND = ROOT / 'llm'
STATE = ROOT / '.runtime/colab/glm'
SESSION = 'glm53-a100'
STRATA_PYTHONS = (ROOT / 'strata/terminal/.venv/bin/python', ROOT / 'strata/.venv/bin/python')
# The token stays outside the repository and outside Drive; only its bytes travel to the scratch SSD.
HF_TOKEN_FILE = Path.home() / '.config' / 'hf' / 'token'
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
BOOTSTRAP_DIAGNOSTICS = r"""
import pathlib, re
path = pathlib.Path('/content/glm53-a100') / 'bootstrap.log'
text = path.read_text(errors='replace') if path.exists() else ''
print('\n'.join(text.splitlines()[-80:]))
matches = re.findall(r'^COLAB_PRIVACY_DIAGNOSTIC=(/dev/shm/colab-privacy-[^\s/]+/inference\.log)$', text, re.M)
if matches:
    log = pathlib.Path(matches[-1])
    if log.exists():
        print('\n--- Inference diagnostics (copied from RAM) ---')
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size - 65536))
            print(stream.read().decode(errors='replace'))
"""
BOOTSTRAP_READER = """
import json, sys
from pathlib import Path
work, offset = Path(sys.argv[1]), int(sys.argv[2])
try:
    pid = int((work / 'bootstrap.pid').read_text())
    alive = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
except (OSError, ValueError, IndexError):
    alive = False
with (work / 'bootstrap.log').open('rb') as stream:
    size = stream.seek(0, 2)
    if size < offset:
        offset = 0
    stream.seek(offset)
    lines = []
    while stream.tell() - offset < 1024 * 1024:
        start = stream.tell()
        line = stream.readline()
        if not line:
            break
        if not line.endswith(b'\\n') and alive:
            stream.seek(start)
            break
        lines.append(line)
    offset = stream.tell()
    stream.seek(max(0, size - 4096))
    recent = stream.read().splitlines()
    complete = any(line.startswith(b'GLM_PREPARE_COMPLETE ') for line in recent)
    explicit_failure = (work / 'failed').exists() or b'GLM_BOOTSTRAP_FAILED' in recent
print(json.dumps({'offset': offset, 'text': b''.join(lines).decode('utf-8', errors='replace'),
                  'failed': explicit_failure or (not alive and offset >= size and not complete)}))
"""


def say(message):
    print('[glm53-a100]', message, flush=True)


def manifest():
    return json.loads((HERE / 'manifest.json').read_text())


def select_variant(name):
    """Pick the startup variant; the default comes from manifest.json."""
    data = manifest()
    options = data['variants']
    chosen = name or data.get('default_variant')
    if chosen not in options:
        raise RuntimeError('--variant は ' + ' / '.join(sorted(options)) + ' のどれかにしてください。')
    return chosen, options[chosen]


def select_context(profile, requested):
    """Each variant declares its own context options; the manifest default wins when none is asked for."""
    value = requested or profile['default_context']
    if value not in profile['contexts']:
        raise RuntimeError('--context は ' + ' / '.join(map(str, profile['contexts'])) + ' のどれかにしてください。')
    return value


def profile_for_model(model):
    for name, profile in manifest()['variants'].items():
        if profile['model'] == model:
            return name, profile
    return None, None


def proc_identity(pid):
    try:
        # Fields after the parenthesized command start at proc stat field 3.
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def health(port, model=None):
    """Readiness for either engine.

    Maya answers /health with its model and max_context; llama.cpp answers /health with only a status
    and keeps the model name and n_ctx in /props. Both serve /props, so probe /health for readiness and
    /props for identity. A loading engine reports max_context 0, which is not ready.
    """
    try:
        with OPENER.open(f'http://127.0.0.1:{port}/health', timeout=3) as response:
            info = json.load(response)
        if info.get('status') != 'ok':
            return None
        with OPENER.open(f'http://127.0.0.1:{port}/props', timeout=3) as response:
            props = json.load(response)
    except (OSError, ValueError, urllib.error.URLError):
        return None
    served = {profile['model'] for profile in manifest()['variants'].values()}
    name = props.get('model_alias') or info.get('model')
    if name not in served or (model is not None and name != model):
        return None
    context = (props.get('default_generation_settings') or {}).get('n_ctx') or info.get('max_context')
    if not isinstance(context, int) or context <= 0:
        return None
    info['model'] = name
    info['max_context'] = context
    return info


def available_port(port):
    with socket.socket() as stream:
        stream.bind(('127.0.0.1', port))


def colab_interpreter():
    entrypoint = Path(shutil.which('colab'))
    with entrypoint.open() as entry:
        interpreter = shlex.split(entry.readline().strip().removeprefix('#!'))
    if not interpreter or 'python' not in interpreter[-1]:
        raise RuntimeError('colabのPython起動環境を判定できません。--drive-auth browser を使用してください。')
    return interpreter


def catalog(context, profile):
    result = json.loads((ROOT / 'codex/models.json').read_text())
    model = result['models'][0]
    bundled = subprocess.run(['codex', 'debug', 'models', '--bundled'], capture_output=True, text=True, check=True)
    models = json.loads(bundled.stdout)['models']
    standard = next((entry for entry in models if entry['slug'] == 'gpt-6.1-sol'), None)
    if standard is None:
        standard = next(entry for entry in models if entry.get('base_instructions'))
    model.update({key: standard[key] for key in ('base_instructions', 'model_messages')})
    model.update(slug=profile['model'], display_name=profile['display_name'],
                 description='GLM-5.3 on Colab A100, Google Drive weights.',
                 context_window=context, max_context_window=context,
                 input_modalities=['text', 'image'] if profile.get('vision') else ['text'],
                 supports_image_detail_original=bool(profile.get('vision')))
    path = STATE / 'models.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    return path


def codex_command(port, context, arguments, profile):
    settings = {
        'model': profile['model'], 'model_provider': 'glm53_colab',
        'model_catalog_json': str(STATE / 'models.json'),
        'model_context_window': context, 'model_auto_compact_token_limit': context * 3 // 4,
        'model_reasoning_effort': 'high', 'show_raw_agent_reasoning': True,
        'model_providers.glm53_colab.name': profile['provider_name'],
        'model_providers.glm53_colab.base_url': f'http://127.0.0.1:{port}/v1',
        'model_providers.glm53_colab.wire_api': 'responses',
        'model_providers.glm53_colab.requires_openai_auth': False,
        'model_providers.glm53_colab.supports_websockets': False,
        'model_providers.glm53_colab.stream_idle_timeout_ms': 600000,
        'features.apps': False, 'features.multi_agent': False,
        'sandbox_mode': 'workspace-write', 'sandbox_workspace_write.network_access': True,
    }
    search = ROOT / 'agents/search-mcp'
    if (search / '.venv/bin/python').is_file():
        settings.update({
            'mcp_servers.local_web_search.command': str(search / '.venv/bin/python'),
            'mcp_servers.local_web_search.args': [str(search / 'server.py')],
            'mcp_servers.local_web_search.enabled': True,
            'mcp_servers.local_web_search.startup_timeout_sec': 30,
            'mcp_servers.local_web_search.tool_timeout_sec': 45,
        })
    command = ['codex', '--no-daemon']
    for key, value in settings.items():
        command += ['-c', key + '=' + json.dumps(value, ensure_ascii=False)]
    return command + list(arguments)


@contextlib.contextmanager
def codex_api(port, profile):
    """Expose Responses locally for Maya, whose pinned server only speaks Chat Completions."""
    if profile['engine'] != 'maya':
        yield port
        return
    python = (sys.executable if importlib.util.find_spec('jinja2') else
              next((path for path in STRATA_PYTHONS if os.access(path, os.X_OK)), None))
    if python is None:
        raise RuntimeError('Maya Responses変換にJinja2が必要です。strata/terminal/.venvをセットアップしてください。')
    child = subprocess.Popen([python, str(HERE / 'responses_proxy.py'), str(port)],
                             stdout=subprocess.PIPE, text=True)
    try:
        ready, _, _ = select.select([child.stdout], [], [], 10)
        line = child.stdout.readline().strip() if ready else ''
        if not line.isdecimal() or child.poll() is not None:
            raise RuntimeError('Maya Responses変換器を起動できませんでした。')
        yield int(line)
    finally:
        if child.poll() is None:
            child.terminate()
        child.wait(timeout=5)
        child.stdout.close()


class CommandTimeout(RuntimeError):
    """A local command deadline, distinguishable from remote Python failures."""


class Session:
    def __init__(self, args):
        self.args = args
        self.requested_variant = getattr(args, 'variant', None)
        self.variant, self.profile = select_variant(self.requested_variant)
        self.children = []
        self.owned = False
        self.drive_mounted = False
        self.master = None
        self.bootstrap_offset = 0
        self.socket = f'/tmp/glm53-a100-{os.getuid()}-{uuid.uuid4().hex[:12]}.sock'

    def prepare_variants(self):
        """prepare without --variant covers every variant, so one runtime builds all caches."""
        return [self.variant] if self.requested_variant else sorted(manifest()['variants'])

    def run(self, command, *, timeout=None, stream_output=False, progress=None, **kwargs):
        process = subprocess.Popen(command, **kwargs)
        self.children.append(process)
        try:
            if stream_output:
                stdout = self.stream(process, timeout)
            else:
                if progress:
                    deadline = time.monotonic() + timeout
                    while True:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(command, timeout)
                        try:
                            stdout, _ = process.communicate(timeout=min(30, remaining))
                            break
                        except subprocess.TimeoutExpired:
                            if time.monotonic() >= deadline:
                                raise
                            say(progress)
                else:
                    stdout, _ = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
            raise CommandTimeout(f'{command[0]} の待機時間上限（{timeout}秒）を超えました。') from None
        finally:
            for stream in (process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command, output=stdout)
        return stdout

    @staticmethod
    def stream(process, timeout):
        deadline = time.monotonic() + timeout
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        chunks = []
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            while selector.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(process.args, timeout)
                for key, _ in selector.select(min(1, remaining)):
                    data = os.read(key.fd, 65536)
                    if not data:
                        selector.unregister(key.fileobj)
                        continue
                    text = decoder.decode(data)
                    chunks.append(text)
                    sys.stdout.write(text)
                    sys.stdout.flush()
        tail = decoder.decode(b'', final=True)
        chunks.append(tail)
        sys.stdout.write(tail)
        process.wait(timeout=max(0.01, deadline - time.monotonic()))
        return ''.join(chunks)

    def colab(self, *arguments, **kwargs):
        return self.run(['colab', *arguments], **kwargs)

    def upload_hf_token(self, remote_dir):
        """Put the HuggingFace token on the runtime scratch SSD.

        colab upload carries the bytes through the contents API, so the value never enters a
        command line, the executed cell text, or the CLI debug log.  It lands on the scratch
        disk rather than Drive, so it disappears with the runtime instead of outliving the run.
        """
        if not HF_TOKEN_FILE.is_file():
            say(f'HuggingFace トークンがありません（{HF_TOKEN_FILE}）。モデルは無認証でダウンロードします。')
            return
        self.colab('upload', '-s', SESSION, str(HF_TOKEN_FILE), remote_dir + '/.hf_token', timeout=45)
        say('HuggingFace トークンをランタイム SSD に転送しました（値自体はログに残りません）。')

    def save_code_failure(self, stage, attempt, timeout, error_type):
        # Control metadata only; never copy authentication headers or VM output.
        path = STATE / 'setup-error.json'
        record = {'time_unix': time.time(), 'stage': stage, 'attempt': attempt,
                  'timeout_seconds': timeout, 'error_type': error_type}
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
        path.chmod(0o600)

    def code(self, code, *, quiet=False, timeout=60, progress=None, retry_safe=False,
             stage='Colabセル実行'):
        # Only explicitly idempotent setup may be retried. In particular, never
        # retry Popen/bootstrap or Drive flush after an ambiguous client timeout.
        attempts = 3 if retry_safe else 1
        for attempt in range(1, attempts + 1):
            # colab-cli can exit 0 even when notebook Python raises. A marker
            # printed AFTER the whole script proves completion; source echoes do not.
            marker = 'GLM_EXEC_OK_' + uuid.uuid4().hex
            path = STATE / 'execute.py'
            path.write_text(f'exec(compile({code!r}, "glm-setup", "exec"))\nprint({marker!r})\n')
            try:
                output = self.colab('exec', '-s', SESSION, '-f', str(path),
                                    '--timeout', str(max(1, timeout - 5)), timeout=timeout,
                                    progress=progress, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True)
            except CommandTimeout as exc:
                self.save_code_failure(stage, attempt, timeout, type(exc).__name__)
                if attempt < attempts:
                    say(f'{stage}: {timeout:g}秒で完了を確認できませんでした。接続を作り直して再試行します（{attempt + 1}/{attempts}）。')
                    continue
                raise CommandTimeout(f'{stage}: {exc} 診断: {STATE / "setup-error.json"}') from None
            except subprocess.CalledProcessError as exc:
                self.save_code_failure(stage, attempt, timeout, type(exc).__name__)
                raise
            lines = output.splitlines()
            completed = marker in lines
            output = '\n'.join(line for line in lines if line != marker)
            if output and not quiet:
                print(output, flush=True)
            if not completed:
                self.save_code_failure(stage, attempt, timeout, 'IncompleteExecution')
                raise RuntimeError(f'{stage}: Colab側のPython実行に失敗しました（実行完了を確認できません）。')
            return output

    def allocate(self):
        if not shutil.which('colab'):
            raise RuntimeError('colab is required.')
        status = self.colab('status', '-s', SESSION, stdout=subprocess.PIPE, text=True, timeout=30)
        if f"Session '{SESSION}' not found." not in status:
            raise RuntimeError(f'Session {SESSION} already exists. Use {LLM_COMMAND} colab glm stop first.')
        self.owned = True  # Also clean up an allocation interrupted before READY.
        say('ColabにA100 high-memの割当を要求します（最大5分）。')
        try:
            output = self.colab('new', '-s', SESSION, '--gpu', 'A100', '--high-mem', timeout=300,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        except subprocess.CalledProcessError as exc:
            output = exc.output or ''
            unavailable = 'Service Unavailable' in output
            record = {'stage': 'allocation', 'time_unix': time.time(), 'gpu': 'A100', 'high_mem': True,
                      'returncode': exc.returncode,
                      'reason': 'service_unavailable' if unavailable else 'unknown'}
            path = STATE / 'allocation-error.json'
            path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
            path.chmod(0o600)
            if unavailable:
                raise RuntimeError(
                    'ColabがA100 high-memの割当要求に503 Service Unavailableを返しました。'
                    'GDrive認証には進んでいません。空き状況またはサービス側の問題が考えられますが、'
                    '詳細理由は未確定です。時間を置いて同じコマンドを再実行してください。'
                ) from None
            if output:
                print(output, flush=True)
            raise
        if output:
            print(output.rstrip(), flush=True)

    def save_drive_diagnostics(self, info):
        path = STATE / 'drive-mount-error.json'
        path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n')
        path.chmod(0o600)
        say(f'GDriveマウント診断を保存しました: {path}')

    def mount_drive_browser(self, probe):
        say('次のURLは、今回作成したruntimeをColabのブラウザ画面で開きます。')
        self.colab('url', '-s', SESSION, timeout=20)
        say('開いたノートブックのセルで次を実行して、Driveアクセスを許可してください。')
        print("from google.colab import drive\ndrive.mount('/content/drive')", flush=True)
        say('A100 runtimeは割当済みです。ブラウザで新しいruntimeを作成しないでください。')
        say('マウント成功後にこのターミナルでEnter。操作待ちは最大5分です。')
        self.run([sys.executable, '-c', 'input()'], timeout=300)
        say('GDriveを確認します（最大20秒）。')
        output = self.code(probe, quiet=True, timeout=20)
        if 'GLM_DRIVE=true' not in output.splitlines():
            raise RuntimeError('Drive mount failed')

    def mount_drive(self):
        probe = "import os, json\nprint('GLM_DRIVE=' + json.dumps(os.path.ismount('/content/drive') and os.path.isdir('/content/drive/MyDrive')))\n"
        say('GDriveのマウント状態を確認します（最大20秒）。')
        output = self.code(probe, quiet=True, timeout=20)
        if 'GLM_DRIVE=true' in output.splitlines():
            self.drive_mounted = True
            return
        if not sys.stdin.isatty():
            raise RuntimeError(f'GDrive authorization needs a terminal. Run {LLM_COMMAND} colab glm start in your terminal.')
        try:
            if getattr(self.args, 'drive_auth', 'cli') == 'browser':
                self.mount_drive_browser(probe)
                self.drive_mounted = True
                return
            say('Google Driveの認証画面が出たら、表示された要求権限をすべて選択して許可し、ターミナルに戻ってください。')
            # Launch with the CLI's own environment so its SDK is available.
            output = self.run([*colab_interpreter(), str(HERE / 'mount_helper.py'), '-s', SESSION],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              stream_output=True, timeout=300)
            records = [line.removeprefix('GLM_DRIVE_RESULT=') for line in output.splitlines()
                       if line.startswith('GLM_DRIVE_RESULT=')]
            info = json.loads(records[-1]) if records else None
            if not info or not info.get('mounted') or not info.get('mydrive_exists') or info.get('mount_error_type'):
                if info:
                    self.save_drive_diagnostics(info)
                raise RuntimeError('Drive mount failed')
            self.drive_mounted = True
        except Exception as exc:
            # Never reattach with another exec after a failed CLI mount: that
            # was the silent wait observed here. Diagnostics come from the cell.
            say(str(exc))
            raise RuntimeError('GDriveのマウントに失敗しました。モデル準備を中止してruntimeを停止します。') from exc

    def check_drive(self):
        self.allocate()
        self.mount_drive()
        say('GDriveのマウントとMyDriveを確認しました。')

    def ssh(self, remote_command):
        result = subprocess.run(['ssh', '-S', self.socket, '-o', 'BatchMode=yes',
                                 'root@colab-runtime', remote_command],
                                capture_output=True, text=True, timeout=15)
        if result.returncode:
            raise RuntimeError('SSH connection lost: ' + result.stderr.strip())
        return result.stdout

    def bootstrap_output(self):
        """Read new complete lines once; retain a byte cursor instead of replaying a tail window."""
        result = json.loads(self.ssh(shlex.join([
            'python3', '-c', BOOTSTRAP_READER, '/content/glm53-a100', str(self.bootstrap_offset)])))
        self.bootstrap_offset = result['offset']
        return result['text'] + ('\nGLM_BOOTSTRAP_FAILED\n' if result['failed'] else '')

    def save_bootstrap_error(self):
        full = self.ssh('python3 -c ' + shlex.quote(BOOTSTRAP_DIAGNOSTICS))
        (STATE / 'bootstrap-error.log').write_text(full)
        raise RuntimeError(f'Bootstrap failed. See {STATE / "bootstrap-error.log"}')

    def start(self, prepare=False):
        remote_port = manifest()['server_port']
        if not isinstance(remote_port, int) or not 1 <= remote_port <= 65535 or remote_port == 8080:
            raise RuntimeError('manifest must select a dedicated remote GLM port, not Colab port 8080.')
        tools = ('colab', 'ssh', 'ssh-keygen') if prepare else ('colab', 'ssh', 'ssh-keygen', 'codex')
        for tool in tools:
            if not shutil.which(tool):
                raise RuntimeError(f'{tool} is required.')
        if not prepare:
            available_port(self.args.port)
            catalog(self.args.context, self.profile)  # Verify Codex integration before renting a GPU.
        identity = STATE / 'id_ed25519'
        if not identity.is_file():
            self.run(['ssh-keygen', '-t', 'ed25519', '-N', '', '-f', str(identity), '-q'])
        self.allocate()
        self.mount_drive()
        say('Drive認証後のruntime再接続・準備を確認します（1回最大120秒、タイムアウト時は最大3回）。')
        self.code("from pathlib import Path\nimport os\nassert os.path.ismount('/content/drive') and Path('/content/drive/MyDrive').is_dir(), 'Drive mount failed'\nPath('/content/glm53-a100').mkdir(exist_ok=True)\n",
                  timeout=120, retry_safe=True, stage='runtime再接続・準備',
                  progress='runtime再接続・準備の完了を待っています。')
        for name in ('remote.py', 'manifest.json'):
            self.colab('upload', '-s', SESSION, str(HERE / name), 'content/glm53-a100/' + name, timeout=45)
        self.colab('upload', '-s', SESSION, str(HERE.parent / 'colab_privacy.py'),
                   'content/glm53-a100/colab_privacy.py', timeout=45)
        self.upload_hf_token('content/glm53-a100')
        remote_args = ['python3', '-B', '-u', '/content/glm53-a100/remote.py', '--data-dir', self.args.data_dir]
        if prepare:
            # Without --variant the remote prepares every variant; each one uses its own default context.
            remote_args.append('--prepare')
            if self.requested_variant:
                remote_args += ['--variant', self.requested_variant, '--context', str(self.args.context)]
        else:
            remote_args += ['--context', str(self.args.context), '--variant', self.variant]
        if self.args.reverify:
            remote_args.append('--reverify')
        remote_args.append('--skip-cache-mtime' if getattr(self.args, 'skip_cache_mtime', True)
                           else '--no-skip-cache-mtime')
        self.code('import subprocess\nfrom pathlib import Path\n'
                  "log=open('/content/glm53-a100/bootstrap.log','ab',buffering=0)\n"
                  f'p=subprocess.Popen({remote_args!r},stdout=log,stderr=log,start_new_session=True)\n'
                  "Path('/content/glm53-a100/bootstrap.pid').write_text(str(p.pid))\nprint('BOOTSTRAP_PID',p.pid)\n", stage='モデル準備プロセス起動')
        self.open_tunnel(None if prepare else remote_port)
        if prepare:
            return self.wait_prepare()
        return self.wait_ready()

    def open_tunnel(self, remote_port):
        """The multiplexed SSH connection; a port forward only when a server will answer on the far side."""
        identity = STATE / 'id_ed25519'
        proxy = shlex.join(['colab', 'ssh', '--proxy-mode', '-s', SESSION, '--identity', str(identity)])
        ssh_log = (STATE / 'ssh.log').open('ab', buffering=0)
        command = ['ssh', '-M', '-S', self.socket, '-N', '-i', str(identity),
                   '-o', 'IdentitiesOnly=yes', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=60',
                   '-o', 'ServerAliveInterval=10', '-o', 'ServerAliveCountMax=3',
                   '-o', 'ExitOnForwardFailure=yes', '-o', 'StrictHostKeyChecking=accept-new',
                   '-o', f'UserKnownHostsFile={STATE / "known_hosts"}',
                   '-o', 'HostKeyAlias=glm53-a100-' + uuid.uuid4().hex,
                   '-o', 'ProxyCommand=' + proxy]
        if remote_port:
            command += ['-L', f'127.0.0.1:{self.args.port}:127.0.0.1:{remote_port}']
        self.master = subprocess.Popen(command + ['root@colab-runtime'], stdout=ssh_log, stderr=ssh_log,
                                       start_new_session=True)
        ssh_log.close()
        self.children.append(self.master)

    def wait_ready(self):
        deadline = time.monotonic() + self.args.startup_minutes * 60
        while time.monotonic() < deadline:
            if self.master.poll() is not None:
                raise RuntimeError(f'SSH tunnel failed. See {STATE / "ssh.log"}')
            if health(self.args.port, self.profile['model']):
                say(f'準備完了: http://127.0.0.1:{self.args.port}/v1 ({self.variant})')
                return
            if Path(self.socket).exists():
                tail = self.bootstrap_output()
                if tail:
                    print(tail.rstrip(), flush=True)
                if 'GLM_BOOTSTRAP_FAILED' in tail:
                    self.save_bootstrap_error()
            time.sleep(5)
        raise RuntimeError('Startup timed out; attempting Drive sync before stopping the runtime.')

    def wait_prepare(self):
        """No server to probe: the bootstrap prints its completion line and exits by itself."""
        deadline = time.monotonic() + self.args.startup_minutes * 60
        last_notice = time.monotonic()
        while time.monotonic() < deadline:
            if self.master.poll() is not None:
                raise RuntimeError(f'SSH tunnel failed. See {STATE / "ssh.log"}')
            if Path(self.socket).exists():
                tail = self.bootstrap_output()
                if tail:
                    print(tail.rstrip(), flush=True)
                    last_notice = time.monotonic()
                elif time.monotonic() - last_notice >= 30:
                    say(f'新しいログがまだありません。別ターミナルの {LLM_COMMAND} colab glm progress で読取位置・子プロセスを確認できます。')
                    last_notice = time.monotonic()
                if 'GLM_BOOTSTRAP_FAILED' in tail:
                    self.save_bootstrap_error()
                if 'GLM_PREPARE_COMPLETE' in tail:
                    say('重みとエンジンの準備が完了しました。GDriveにキャッシュされています。')
                    return
            time.sleep(5)
        raise RuntimeError('Prepare timed out; attempting Drive sync before stopping the runtime.')

    def flush_drive(self):
        minutes = getattr(self.args, 'flush_minutes', 1440.0)
        seconds = max(1, int(minutes * 60))
        say(f'GDriveの未同期データを同期してから停止します（最大{minutes:g}分）。')
        helper = (HERE / 'shutdown_remote.py').read_text()
        code = (f'ns={{"__name__":"glm_shutdown"}}\nexec(compile({helper!r}, "glm-shutdown", "exec"), ns)\n'
                f'result=ns["shutdown"]({seconds})\nprint("GLM_DRIVE_SYNC=" + result)\n')
        record = {'time_unix': time.time(), 'timeout_seconds': seconds, 'confirmed': False}
        path = STATE / 'drive-sync-status.json'
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
        path.chmod(0o600)
        try:
            output = self.code(code, quiet=True, timeout=seconds + 180,
                               progress='GDriveの同期完了を待っています。同期中もruntimeは稼働しています。',
                               stage='GDrive同期')
            if 'GLM_DRIVE_SYNC=flushed' not in output.splitlines():
                raise RuntimeError('Drive was not mounted; cloud sync could not be confirmed.')
            record['confirmed'] = True
            self.drive_mounted = False
            say('GDriveの同期完了を確認しました。')
        except Exception as exc:
            record['error_type'] = type(exc).__name__
            say('GDriveの同期完了を確認できませんでした。未同期データを保護するためruntimeを残します。')
            say(f'再試行: {LLM_COMMAND} colab glm stop（待機中もruntimeの利用時間を消費します）。')
        record['finished_at'] = time.time()
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
        return record['confirmed']

    def close(self):
        # Ignore further Ctrl+C while returning the billable runtime.
        signal.alarm(0)
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGALRM):
            signal.signal(sig, signal.SIG_IGN)
        for child in reversed(self.children):
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
        sync_confirmed = True
        if self.owned:
            if self.drive_mounted:
                sync_confirmed = self.flush_drive()
            if sync_confirmed:
                say('runtimeを停止します。')
                stop_runtime()
        return sync_confirmed


def stop_runtime():
    subprocess.run(['colab', 'stop', '-s', SESSION], check=True, timeout=120)
    result = subprocess.run(['colab', 'status', '-s', SESSION], check=True,
                            capture_output=True, text=True, timeout=60)
    if f"Session '{SESSION}' not found." not in result.stdout:
        raise RuntimeError('Runtime stop could not be confirmed. Run colab stop -s glm53-a100 manually.')
    say('runtime停止を確認しました。')


def stop(args=None):
    path = STATE / 'session.json'
    state = json.loads(path.read_text()) if path.is_file() else {}
    pid = state.get('pid')
    owner_alive = bool(pid and pid != os.getpid() and state.get('identity') is not None
                       and proc_identity(pid) == state['identity'])
    if getattr(args, 'force', False):
        # --force explicitly chooses runtime release over outstanding writes.
        if owner_alive:
            os.kill(pid, signal.SIGKILL)
        stop_runtime()
        path.unlink(missing_ok=True)
        return
    minutes = getattr(args, 'flush_minutes', 1440.0)
    if owner_alive:
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + max(minutes, state.get('flush_minutes', minutes)) * 60 + 240
        notice = time.monotonic() + 30
        say('起動元の終了処理とGDrive同期を待ちます。')
        while proc_identity(pid) == state['identity'] and path.exists():
            if time.monotonic() >= deadline:
                raise RuntimeError('起動元の同期待ちが上限に達しました。未同期データ保護のためruntimeを残しています。')
            if time.monotonic() >= notice:
                say('起動元の同期・停止処理を待っています。')
                notice = time.monotonic() + 30
            time.sleep(0.25)
    # A crashed owner or a previous flush failure still needs a verified flush.
    result = subprocess.run(['colab', 'status', '-s', SESSION], check=True,
                            capture_output=True, text=True, timeout=60)
    if f"Session '{SESSION}' not found." in result.stdout:
        path.unlink(missing_ok=True)
        say('runtime停止を確認しました。')
        return
    instance = Session(argparse.Namespace(flush_minutes=minutes))
    if not instance.flush_drive():
        raise RuntimeError('GDriveの同期を確認できないためruntimeを停止していません。')
    stop_runtime()
    path.unlink(missing_ok=True)


def interrupted(signum, frame):
    raise KeyboardInterrupt(f'signal {signum}')


def progress():
    """Use the supervisor's existing SSH socket; no new runtime or Drive auth."""
    sockets = sorted(Path('/tmp').glob(f'{SESSION}-{os.getuid()}-*.sock'),
                     key=lambda path: path.stat().st_mtime, reverse=True)
    helper = (HERE / 'progress_remote.py').read_text()
    for path in sockets:
        result = subprocess.run(['ssh', '-S', str(path), '-o', 'BatchMode=yes',
                                 '-o', 'ConnectTimeout=5', 'root@colab-runtime', 'python3 -'],
                                input=helper, capture_output=True, text=True, timeout=15)
        if result.returncode == 0:
            print(result.stdout.rstrip(), flush=True)
            return
    raise RuntimeError('稼働中のGLM SSH接続が見つかりません。prepare/startのターミナルを確認してください。')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['start', 'stop', 'codex', 'client', 'prepare', 'status', 'progress', 'doctor', 'check-drive'])
    parser.add_argument('--port', type=int, default=8086)
    parser.add_argument('--context', type=int, help='Context length; the options differ per variant (see manifest.json)')
    parser.add_argument('--data-dir', default='/content/drive/MyDrive/GLM53-data')
    parser.add_argument('-u', dest='variant', action='store_const', const='flash-uncensored', help='Use the uncensored variant')
    parser.add_argument('-v', '--variant', help='Model variant: flash / flash-uncensored / full (default from manifest.json; '
                                         'prepare without it covers all three)')
    parser.add_argument('--max-hours', type=float,
                        help='Hard runtime lifetime, including setup (default 6 hours; 10 for prepare)')
    parser.add_argument('--startup-minutes', type=float,
                        help='Maximum first-run setup: downloads plus the engine build (default 240 minutes; 480 for prepare)')
    parser.add_argument('--flush-minutes', type=float,
                        help='Drive flush wait (default 24 hours, as in Colab; failure preserves runtime; extra to max-hours)')
    parser.add_argument('--force', action='store_true', help='stop only: skip Drive sync and discard outstanding writes')
    parser.add_argument('--reverify', action='store_true', help='Read and hash all cached model files again')
    parser.add_argument('--skip-cache-mtime', action=argparse.BooleanOptionalAction, default=True,
                        help='Ignore modification time of size/SHA-256 verified cache (default); --reverify wins')
    parser.add_argument('--drive-auth', choices=['cli', 'browser'], default='cli',
                        help='Drive mounting via CLI or the browser UI of the existing runtime')
    args, extra = parser.parse_known_args()
    if args.force and args.command != 'stop':
        parser.error('--force is supported only with stop')
    if extra[:1] == ['--']:
        extra = extra[1:]
    if extra and args.command not in ('client', 'codex'):
        parser.error('Extra arguments are supported only after client/codex --')
    limits = {'prepare': (10.0, 480.0, 1440.0)}.get(args.command, (6.0, 240.0, 1440.0))
    args.max_hours = limits[0] if args.max_hours is None else args.max_hours
    args.startup_minutes = limits[1] if args.startup_minutes is None else args.startup_minutes
    args.flush_minutes = limits[2] if args.flush_minutes is None else args.flush_minutes
    if not 1 <= args.port <= 65535 or args.max_hours <= 0 or args.startup_minutes <= 0 or args.flush_minutes <= 0:
        parser.error('port and time limits must be positive and valid')
    data = Path(args.data_dir)
    if '..' in data.parts or not data.is_relative_to('/content/drive/MyDrive'):
        parser.error('--data-dir must be within /content/drive/MyDrive')
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    STATE.chmod(0o700)
    if args.command == 'doctor':
        say('Required tools: ' + ', '.join(f'{name}={shutil.which(name) or "MISSING"}' for name in ('colab', 'ssh', 'ssh-keygen', 'codex')))
        say('Drive destination: ' + args.data_dir)
        variant, profile = select_variant(args.variant)
        args.context = select_context(profile, args.context)
        say('Model variants: ' + ', '.join(sorted(manifest()['variants'])))
        say(f'Selected variant: {variant} ({profile["model"]}, engine {profile["engine"]}, context {args.context})')
        say('GGUF bytes: ' + str(sum(x['size'] for x in profile['files'])))
        catalog(args.context, profile)
        say('Codex model catalog generated; no runtime allocated.')
        return 0
    if args.command == 'stop':
        stop(args)
        return 0
    if args.command == 'progress':
        progress()
        return 0
    if args.command == 'status':
        subprocess.run(['colab', 'status', '-s', SESSION], check=True)
        say('API: ' + json.dumps(health(args.port), ensure_ascii=False))
        return 0
    if args.command == 'client':
        info = health(args.port)
        if not info:
            raise RuntimeError(f'Start {LLM_COMMAND} colab glm start in another terminal first.')
        running, profile = profile_for_model(info['model'])
        if args.variant and args.variant != running:
            raise RuntimeError(f'稼働中の変種は {running} です。{args.variant} を使うには先に stop して起動し直す。')
        context = info['max_context']
        catalog(context, profile)
        say('接続先の変種: ' + running)
        with codex_api(args.port, profile) as api_port:
            return subprocess.call(codex_command(api_port, context, extra, profile))
    lock = (STATE / 'session.lock').open('a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError('Supervisor already running. Use client or stop.') from None
    state_path = STATE / 'session.json'
    session = Session(args)
    preparing = session.prepare_variants() if args.command == 'prepare' else [session.variant]
    if args.command == 'prepare' and args.context and len(preparing) > 1:
        parser.error('--context を prepare で使うには --variant を1つに決めてください（変種ごとに既定値が使われます）')
    args.context = select_context(session.profile, args.context)
    state_path.write_text(json.dumps({'pid': os.getpid(), 'identity': proc_identity(os.getpid()),
                                     'port': args.port, 'variant': ','.join(preparing),
                                     'context': args.context, 'flush_minutes': args.flush_minutes}))
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, interrupted)
    signal.alarm(max(1, int(args.max_hours * 3600)))
    result = 0
    try:
        if args.command == 'check-drive':
            session.check_drive()
            return 0
        session.start(prepare=args.command == 'prepare')
        if args.command == 'prepare':
            say('GDriveを同期してruntimeを停止します。')
            return 0
        api = codex_api(args.port, session.profile) if args.command == 'codex' else contextlib.nullcontext(args.port)
        with api as api_port:
            child = None
            if args.command == 'codex':
                child = subprocess.Popen(codex_command(api_port, args.context, extra, session.profile))
                session.children.append(child)
            else:
                say(f'このターミナルは起動したまま使います。Ctrl+C または別ターミナルの {LLM_COMMAND} colab glm stop で終了。')
                say(f'Codex: {LLM_COMMAND} colab glm client -- [Codex arguments]')
                say(f'起動した変種: {session.variant} ({session.profile["model"]}, context {args.context})')
            while True:
                if session.master.poll() is not None:
                    raise RuntimeError('SSH tunnel closed; stopping runtime.')
                if child and child.poll() is not None:
                    result = child.returncode
                    break
                time.sleep(1)
    except KeyboardInterrupt:
        say('終了要求または時間上限により停止します。')
        result = 130
    finally:
        sync_confirmed = None
        try:
            sync_confirmed = session.close()
        except Exception:
            say(f'終了処理に失敗しました。runtimeを確認し、{LLM_COMMAND} colab glm stop で同期・停止を再試行してください。')
            raise
        else:
            if sync_confirmed is not False:
                state_path.unlink(missing_ok=True)
        finally:
            lock.close()
        if sync_confirmed is False and sys.exc_info()[0] is None:
            raise RuntimeError('GDriveの同期完了を確認できずruntimeを残しています。drive-sync-status.jsonを確認してください。')
    return result


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        say(str(exc))
        sys.exit(1)

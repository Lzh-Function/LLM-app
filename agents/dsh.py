"""Installation and session locations shared by local and Colab DSH clients."""
from pathlib import Path
import os
import shlex
import shutil

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / '.runtime/dsh'
INSTALL = RUNTIME / 'install'
VERSION = '0.2.2-rc.5'


def executable():
    local = INSTALL / 'node_modules/.bin/dsh'
    if os.access(local, os.X_OK):
        return str(local)
    installed = shutil.which('dsh')
    if installed:
        return installed
    raise RuntimeError('DeepSeek Harness requires Node.js >= 24.9. Install it with '
                       f'npm install --prefix {shlex.quote(str(INSTALL))} @deepseek-ai/dsh@{VERSION}')

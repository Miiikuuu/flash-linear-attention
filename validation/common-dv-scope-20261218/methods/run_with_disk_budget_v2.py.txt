# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import argparse
import hashlib
import json
import os
import signal
import shutil
import subprocess
import time
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--report', type=Path, required=True)
parser.add_argument('--timeout', type=int, default=600)
parser.add_argument('--compiler-rss-gib', type=float, default=12)
parser.add_argument('command', nargs=argparse.REMAINDER)
args = parser.parse_args()
command = args.command[1:] if args.command[:1] == ['--'] else args.command
method_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
child = subprocess.Popen(command, start_new_session=True)
start = time.monotonic()
peak = 0
last_compiler = None
reason = None
try:
    while child.poll() is None:
        table = {}
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit():
                continue
            try:
                stat = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
                table[int(proc.name)] = (int(stat[1]), (proc / 'comm').read_text().strip(), int(stat[21])*os.sysconf('SC_PAGE_SIZE'))
            except (OSError, IndexError, ValueError):
                continue
        owned = {child.pid}
        while True:
            expanded = owned | {pid for pid, (parent, _, _) in table.items() if parent in owned}
            if expanded == owned:
                break
            owned = expanded
        for pid in owned:
            if pid not in table:
                continue
            _, name, rss = table[pid]
            if name.startswith(('bisheng', 'ccec', 'ascir', 'mlir')):
                if rss > peak:
                    peak = rss
                    try:
                        last_compiler = Path(f'/proc/{pid}/cmdline').read_bytes().decode().split('\0')[:-1]
                    except OSError:
                        pass
                if rss > args.compiler_rss_gib * 1024**3:
                    reason = 'compiler RSS budget exceeded'
        if shutil.disk_usage(args.report.parent).free < 512*1024**2:
            reason = 'disk free budget exceeded'
        if time.monotonic() - start > args.timeout:
            reason = 'wall time budget exceeded'
        if reason:
            os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            break
        time.sleep(1)
except BaseException as exc:
    reason = 'watchdog exception: ' + type(exc).__name__
finally:
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
result = {'command': command, 'child_pid': child.pid, 'watchdog_sha256': method_sha256, 'child_returncode': child.returncode, 'reason': reason,
          'compiler_peak_rss_bytes': peak, 'last_compiler_command': last_compiler,
          'compiler_rss_budget_gib': args.compiler_rss_gib, 'elapsed_seconds': time.monotonic()-start}
args.report.parent.mkdir(parents=True, exist_ok=True)
args.report.write_text(json.dumps(result, indent=2)+'\n')
raise SystemExit(137 if reason == 'compiler RSS budget exceeded' else 124 if reason else child.returncode)

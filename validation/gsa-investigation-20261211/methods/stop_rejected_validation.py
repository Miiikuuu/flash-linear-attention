# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
# For a list of all contributors, visit:
#   https://github.com/fla-org/flash-linear-attention/graphs/contributors

import json
import os
import signal
import sys
from pathlib import Path

roots = [Path(value) for value in sys.argv[1:]]
full_scripts = {str(root / 'run_forward_full_gate.sh') for root in roots}
outer_scripts = {str(root / 'run_950_forward_gates.sh') for root in roots}
parents = {}
timeouts = {}
for entry in Path('/proc').iterdir():
    if not entry.name.isdigit():
        continue
    try:
        comm = (entry / 'comm').read_text().strip()
        if comm not in ('bash', 'timeout'):
            continue
        args = (entry / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
        ppid = int((entry / 'stat').read_text().split(') ', 1)[1].split()[1])
        if comm == 'bash' and len(args) > 1 and args[1] in full_scripts | outer_scripts:
            parents[int(entry.name)] = {'script': args[1], 'outer': args[1] in outer_scripts}
        if comm == 'timeout':
            timeouts[int(entry.name)] = ppid
    except (FileNotFoundError, ProcessLookupError):
        continue
stopped = []
for pid, info in parents.items():
    if info['outer']:
        os.kill(pid, signal.SIGTERM)
        stopped.append({'pid': pid, 'kind': 'own rejected experiment controller'})
for pid, info in parents.items():
    if info['outer']:
        continue
    children = [child for child, ppid in timeouts.items() if ppid == pid]
    for child in children:
        os.kill(child, signal.SIGTERM)
        stopped.append({'pid': child, 'kind': 'own rejected experiment pytest timeout group'})
    if not children:
        os.kill(pid, signal.SIGTERM)
        stopped.append({'pid': pid, 'kind': 'own rejected experiment between test groups'})
record = {'reason': 'Eight paired rounds show mixed performance; candidate not promoted. Remaining validation intentionally stopped.',
          'stopped': stopped, 'cancelled_groups_are_not_counted_as_passes': True}
for root in roots:
    (root / 'validation-stopped.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record))

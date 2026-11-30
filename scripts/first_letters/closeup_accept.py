"""Small, durable acceptance receipts, separate from expensive strip materialization.

The native annotator writes the same protocol without starting Python or waiting for
orchestrator admission. No region, label or geometry files are changed by a decision.
"""
import datetime
import json
from pathlib import Path
import uuid

from workspace_lock import locked, write_json_atomic


def read(directory):
    path = Path(directory) / 'accept.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def commit(directory):
    directory = Path(directory)
    with locked(directory / 'decision.lock'):
        receipt = read(directory)
        if receipt:
            return receipt
        state = json.loads((directory / 'state.json').read_text(encoding='utf-8'))
        if state.get('state') != 'staged' or not state.get('patch') or not state.get('preview'):
            raise ValueError(f"{directory.name} is not a checked preview ready for acceptance")
        if not (directory.parent.parent/'regions'/state['preview']/'region.json').exists():
            raise ValueError('The checked preview is unavailable')
        receipt = dict(schema='closeup-accept-v1', id=directory.name, token=uuid.uuid4().hex,
                       accepted_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       staged=state)
        write_json_atomic(directory / 'accept.json', receipt)
        return receipt

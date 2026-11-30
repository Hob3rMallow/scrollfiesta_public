"""ZIP actions used by annotator.exe. No agent, polling controller, or model inference.

The GUI saves its labels then submits one ordinary I/O job. Its small result JSON
lets the GUI display the archive or open a separately installed workspace.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import sys
import uuid
import zipfile

from workspace_lock import write_json_atomic


def perform(action, path, workspace, config, result, lines='all', settings=None):
    previous_config = os.environ.get('RV2A_CONFIG')
    try:
        # Bind before importing the legacy reader: even import-time configuration
        # must belong to this window, including when the global config is absent.
        os.environ['RV2A_CONFIG'] = str(config)
        import annotation_zip as Z
        settings = settings or Z.R.H.read(Z.TE.config_file('configs/ink/handoff.json'))
        cfg = Z.R.H.read(config)
        if action == 'export':
            target = Z.TE.local_path(path or settings['folder'])
            if target.suffix.lower() != '.zip':
                stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
                target = target / f'annotations_{stamp}_{uuid.uuid4().hex[:6]}.zip'
            out = Z.export(workspace, target, lines=lines, runs=settings.get('runs', 'latest'),
                           full=settings.get('full', True), cfg=cfg,
                           intermediates=settings.get('include_intermediates', True), source_config=config)
            rec = dict(status='complete', action=action, zip=str(out), message=f'Saved {out}')
        elif action == 'import':
            with zipfile.ZipFile(path) as z:
                top = Z.zip_layout(z)
                handoff = json.loads(z.read(f'{top}/HANDOFF.json'))
                if handoff.get('region_data') != 'full':
                    raise ValueError('This ZIP contains label definitions only. Open a full annotation workspace ZIP.')
            target = Z.ROOT / settings.get('install_root', 'output/handoffs/imported') / (top + '_' + uuid.uuid4().hex[:8])
            dest = Z.install(path, target, cfg=cfg)
            rec = dict(status='complete', action=action, zip=str(path),
                       config=str(dest / 'readerv2_annotate.handoff.json'), workspace=str(dest / 'workspace'),
                       message=f'Opened {top}; installed as a separate workspace')
        else:
            raise ValueError(f'unknown handoff action: {action}')
        write_json_atomic(result, rec)
        print(json.dumps(rec, indent=2), flush=True)
        return 0
    except (Exception, SystemExit) as e:
        write_json_atomic(result, dict(status='failed', action=action, message=str(e)))
        print(f'handoff failed: {e}', file=sys.stderr, flush=True)
        return 1
    finally:
        if previous_config is None:
            os.environ.pop('RV2A_CONFIG', None)
        else:
            os.environ['RV2A_CONFIG'] = previous_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['export', 'import'])
    p.add_argument('--path', required=True)
    p.add_argument('--workspace', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--result', required=True)
    p.add_argument('--lines', default='all')
    a = p.parse_args()
    return perform(a.action, a.path, a.workspace, a.config, a.result, a.lines)


if __name__ == '__main__':
    sys.exit(main())

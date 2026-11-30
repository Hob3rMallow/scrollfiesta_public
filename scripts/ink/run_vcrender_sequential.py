"""A readerv2_vcrender.py box with its best-quality windows run ONE AT A TIME (2026-10-05). The driver runs the three
windows concurrently; on big canvases that exhausted the machine's commit while other jobs ran. Here:
  1. the driver up to the render (export, CT page, render, render check);
  2. each window alone, with the driver's exact inference command (infer_all then finds every canvas and skips);
  3. the driver again for to-sheet, the best-quality mean, publishing, strips and the extra stages given.

    python scripts/ink/run_vcrender_sequential.py <config.json> [final stages]
    (final stages default: main; e.g. main,sheetvol for an annotator box)
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import toolchain_env as TE
PY = TE.venv_python()


def driver(cfg_path, stages, stop_after=None):
    cmd = [str(PY), '-u', 'scripts/ink/readerv2_vcrender.py', '--config', str(cfg_path), '--stages', stages]
    if stop_after:
        cmd += ['--stop-after', stop_after]
    return subprocess.run(cmd, cwd=str(ROOT), env=dict(os.environ, PYTHONPATH=str(ROOT / 'python/src'))).returncode


def main():
    cfg_path = Path(sys.argv[1])
    final = sys.argv[2] if len(sys.argv) > 2 else 'main'
    cfg = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
    if cfg['inference'].get('reader') == 'main_p30m':
        return driver(cfg_path, final)
    box = cfg['boxes'][0]
    tag, mtag, inf = box.lower(), cfg.get('model_tag', 'readerv2'), cfg['inference']
    out = ROOT / cfg['experiment'] / 'boxes' / box
    if not (out / f'{tag}_vcrender.zarr').exists():
        rc = driver(cfg_path, 'main,ctpage', stop_after='render')
        print(f'render stage exit {rc}', flush=True)
        if rc != 0 or not (out / f'{tag}_vcrender.zarr').exists():
            sys.exit(f'render stage failed ({rc})')
    tmp = ROOT / cfg['experiment'] / 'tmp'
    tmp.mkdir(parents=True, exist_ok=True)
    code = ('import sys; from scrollunwrap.ink9um import run_vendored_inference; '
            'sys.exit(run_vendored_inference(sys.argv[1:]))')
    suffix = '' if mtag == 'readerv2' else f'_{mtag}'
    for window, (lo, hi) in inf['windows'].items():
        tif = out / f'{tag}_vcrender_{mtag}_{window}_canvas.tif'
        if tif.exists():
            print(f'{window}: done already', flush=True)
            continue
        part = out / f'{tag}_vcrender_{mtag}_{window}_canvas.partial.tif'
        if part.exists():
            part.unlink()
        args = [str(out / f'{tag}_vcrender.zarr' / '0'), str(ROOT / cfg['model']['checkpoint']), str(part),
                '--mask-path', str(out / f'{tag}_vcrender_mask.tif'), '--overlap', str(inf['overlap']),
                '--blend-mode', inf['blend_mode'], '--direction', inf['direction'], '--no-compile', '--gpus', '0',
                '--batch-size', str(inf['batch_size']), '--num-workers', str(inf['num_workers']),
                '--layer-start', str(lo), '--layer-end', str(hi)]
        env = dict(os.environ, PYTHONPATH=str(ROOT / 'python/src'), TEMP=str(tmp), TMP=str(tmp), OMP_NUM_THREADS='4',
                   **cfg['gpu_env'])
        if window in cfg.get('gpu_by_window', {}):
            env['CUDA_VISIBLE_DEVICES'] = str(cfg['gpu_by_window'][window])
        t = time.time()
        with (out / f'infer_{window}{suffix}.log').open('w') as lf:
            rc = subprocess.run([str(PY), '-c', code, *args], stdout=lf, stderr=subprocess.STDOUT, env=env,
                                cwd=str(ROOT)).returncode
        if rc != 0 or not part.exists():
            sys.exit(f'{window}: inference exit {rc} (see infer_{window}{suffix}.log)')
        part.replace(tif)
        print(f'{window} [{lo},{hi}) done in {time.time() - t:.0f} s', flush=True)
    rc = driver(cfg_path, final)
    print(f'final driver ({final}) exit {rc}', flush=True)
    sys.exit(rc)


if __name__ == '__main__':
    sys.exit(main())

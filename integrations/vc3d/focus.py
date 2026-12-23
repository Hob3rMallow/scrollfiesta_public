"""Turn a VC3D scanner-space focus into a reviewed region job without modifying its volume package."""
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys

CLI = Path(__file__).resolve().parents[2] / 'fiesta.py'


def request(settings, xyz):
    cfg = json.loads(settings.read_text(encoding='utf-8-sig'))
    allowed = {'scroll','voxel_um','mode','grid','zarr','axis','pitch','ct','threshold','out','size_zyx'}
    if set(cfg)-allowed or bool(cfg.get('zarr')) == bool(cfg.get('grid')):
        raise ValueError('Use the documented settings and exactly one grid or zarr path')
    if not all(math.isfinite(v) and 0<=v<100000 for v in xyz):
        raise ValueError('Focus must be a level-0 XYZ position in voxels')
    size = cfg.get('size_zyx',[1,1,1])
    if len(size)!=3 or not all(type(n) is int and 1<=n<=12 for n in size):
        raise ValueError('size_zyx must give three lengths from 1 to 12 in cubes')
    box = []
    for c,n in zip(reversed(xyz),size):
        start = max(0, math.floor(c/128-(n-1)/2))*128
        box.extend([start,start+128*n])
    def path(k):
        return (settings.parent / cfg[k]).resolve()
    tag = 'focus_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
    dest = path('out')/tag
    cmd = [sys.executable,str(CLI),'region','--no-build','--scroll',str(cfg['scroll']),
           '--voxel-um',str(cfg['voxel_um']),'--out',str(dest/'run'),'--box',*map(str,box)]
    for k in ('mode','pitch','threshold','grid','zarr','axis','ct'):
        if k in cfg:
            cmd.extend(['--'+k,str(path(k) if k in ('grid','zarr','axis','ct') else cfg[k])])
    return cmd,dest,tag


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('settings',type=Path)
    ap.add_argument('xyz',type=float,nargs=3)
    ap.add_argument('--plan',action='store_true')
    a = ap.parse_args()
    try:
        cmd,dest,tag = request(a.settings,a.xyz)
        subprocess.run(cmd+['--plan'],check=True)
        if not a.plan:
            subprocess.run(cmd,check=True)
            subprocess.run([sys.executable,str(CLI),'vc3d',str(dest/'run'),str(dest/'segments'),
                            '--prefix',tag],check=True)
    except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as e:
        ap.exit(1,f'Focus job stopped. {e}\n')


if __name__=='__main__':
    main()

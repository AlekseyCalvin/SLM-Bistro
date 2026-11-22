"""Migrate the former media overlay into Bistro's one application environment.

The default prints a plan. --install updates only the dedicated --base venv.
Model workers then use that same interpreter. No second venv is created.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

PINS=['mlx-vlm==0.7.11','pydantic==2.14.2','pydantic-core==2.50.2','starlette==1.10.0',
      'websockets==16.1.1','filelock==4.2.8','pyarrow==26.0.1','typing-inspection==0.4.5']


def plan(base, summary=None):
    base=Path(base).absolute()
    if not (base/'pyvenv.cfg').is_file():raise ValueError('The application runtime must be a dedicated venv')
    return {'environment':str(base),'install':PINS,'remove':['gradio','gradio-client'],'worker_python':str(base/'bin/python')}


def install(base,destination=None,summary=None):
    base=Path(base).absolute()
    if destination and Path(destination).absolute()!=base:raise ValueError('A separate media environment is no longer used; choose --base')
    result=plan(base)
    uv=shutil.which('uv')
    if not uv:raise ValueError('uv is required to migrate the application environment')
    python=str(base/'bin/python')
    subprocess.run([uv,'pip','uninstall','--python',python,'gradio','gradio-client'],check=True)
    subprocess.run([uv,'pip','install','--python',python,'--no-deps',*PINS],check=True)
    # Earlier uv releases can leave these superseded metadata directories when
    # replacing the pre-R1 environment. The new package files are already installed.
    for site in base.glob('lib/python*/site-packages'):
        for old in ('filelock-4.2.6.dist-info','typing_inspection-0.4.4.dist-info'):
            metadata=site/old
            if metadata.is_dir():shutil.rmtree(metadata)
    project=Path(__file__).resolve().parents[2]
    if (project/'pyproject.toml').is_file():
        subprocess.run([uv,'pip','install','--python',python,'--no-deps','-e',str(project)],check=True)
    subprocess.run([uv,'pip','check','--python',python],check=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,default=Path(sys.prefix))
    parser.add_argument('--destination',type=Path)
    parser.add_argument('--summary',type=Path)
    parser.add_argument('--install',action='store_true')
    args=parser.parse_args()
    print(json.dumps(install(args.base,args.destination,args.summary) if args.install else plan(args.base,args.summary),indent=2))

if __name__=='__main__':main()

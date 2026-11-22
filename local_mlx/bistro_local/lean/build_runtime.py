"""Build one application layer for the page and all model workers."""
from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def requirements():
    import tomllib
    for p in Path(__file__).resolve().parents:
        project=p/'pyproject.toml'
        if project.is_file():return tomllib.loads(project.read_text())['project']['dependencies']
    from bistro_local.layers import resource_root
    manifest=resource_root()/'project-requirements.json'
    return json.loads(manifest.read_text()) if manifest.is_file() else md.requires('slm-bistro') or []


def specification(destination, updates=None):
    import tomlkit
    import bistro_local
    from bistro_local.ui_host import source_root
    destination=Path(destination).absolute()
    from bistro_local.layers import resource_root
    resource=resource_root()
    config=tomlkit.parse((resource/'venvstacks.toml').read_text())
    app=config['applications'][0]
    app['requirements']=requirements()+['venvstacks>=0.7,<0.8','tomlkit>=0.13']
    if updates:
        import re
        from bistro_local.runtime_updates import canonical
        for layer in [*config.get('frameworks',[]),*config.get('applications',[])]:
            layer['requirements']=[f'{name}=={updates[canonical(name)]}'+(';' + r.split(';',1)[1] if ';' in r else '')
                if canonical(name:=re.split(r'[<>=!~\[; ]',r)[0]) in updates else r for r in layer['requirements']]
    stage=destination.parent/'_sources'
    stage.mkdir(parents=True,exist_ok=True)
    support=[]
    for name,source in [('bistro_local',Path(bistro_local.__file__).parent),('bistro',source_root()/'bistro'),('assets',source_root()/'assets')]:
        target=stage/name
        if target.exists():shutil.rmtree(target)
        shutil.copytree(source,target,ignore=shutil.ignore_patterns('__pycache__','*.pyc','._*','.DS_Store','layer_resources','r1_evidence'))
        support.append(str(target))
    shutil.copytree(resource,stage/'bistro_local/layer_resources',ignore=shutil.ignore_patterns('_*','requirements','*.generated.toml'))
    (stage/'bistro_local/layer_resources/project-requirements.json').write_text(json.dumps(requirements(),indent=2)+'\n')
    app['support_modules']=support
    app['launch_module']=str(resource/'ui_entry.py')
    destination.write_text(tomlkit.dumps(config))
    return destination


def verify(root):
    from bistro_local.native import Worker
    root=Path(root)
    python=root/'app-ui/bin/python'
    worker=Worker([str(python),'-m','bistro_local.native_worker'],source_mode=False)
    try:return worker.call('versions')
    finally:worker.close()


def build(ui=True, latest=False, work='', updates=None, lock_only=False, activate=False):
    from bistro_local import paths
    folder=Path(work or paths.SETTINGS_DIR/'layers').expanduser().absolute()
    folder.mkdir(parents=True,exist_ok=True)
    spec=specification(folder/'venvstacks.generated.toml',updates)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',UV_NO_CACHE='1',PIP_NO_CACHE_DIR='1',
             XDG_CACHE_HOME=str(folder/'.cache'),PDM_CACHE_DIR=str(folder/'.cache/pdm'))
    include=['--include','app-ui','--include-dependencies']
    base=[sys.executable,'-B','-m','bistro_local.layer_builder']
    reset=['--reset-lock','*'] if latest else []
    commands=[base+['lock',str(spec),'--include','app-ui','--lock-dependencies','--if-needed',*reset]] if lock_only else [
        base+['build',str(spec),*include,'--lock-if-needed',*reset],
        base+['local-export',str(spec),'--output-dir',str(folder/'_export_next'),'--include','app-ui','--publish-dependencies']]
    for command in commands:
        yield '$ '+' '.join(command)
        from bistro_local.runtime_updates import _run
        yield from _run(command,env)
    if lock_only:return
    staged=folder/'_export_next'
    # A directory alias keeps older Swift launchers working with one application
    # site-packages tree; it is not a second environment or dependency lock.
    alias=staged/'app-native'
    if not alias.exists():alias.symlink_to('app-ui',target_is_directory=True)
    values=verify(staged)
    if activate:
        from bistro_local.runtime_updates import _activate
        _activate(staged)
    yield 'PASS unified runtime: '+json.dumps(values,sort_keys=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',default='')
    parser.add_argument('--ui',action='store_true')
    parser.add_argument('--latest',action='store_true')
    parser.add_argument('--updates',default='{}')
    parser.add_argument('--lock-only',action='store_true')
    parser.add_argument('--no-activate',action='store_true')
    args=parser.parse_args()
    for line in build(work=args.work,latest=args.latest,updates=json.loads(args.updates),lock_only=args.lock_only,activate=not args.no_activate):print(line,flush=True)


if __name__=='__main__':main()

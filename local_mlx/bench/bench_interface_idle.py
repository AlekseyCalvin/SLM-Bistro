"""Measure a single isolated app instance, with LaunchServices helper attribution."""
from __future__ import annotations
import argparse,json,os,statistics,subprocess,time
from pathlib import Path
import psutil
from bistro_local import macmon

def main():
 p=argparse.ArgumentParser();p.add_argument('app');p.add_argument('output');p.add_argument('--launcher');p.add_argument('--warmup',type=float,default=15);a=p.parse_args()
 app=Path(a.app).resolve();exe=app/'Contents/MacOS'/('BistroNative' if 'Native' in app.name else 'SLMBistro')
 before={x.pid for x in psutil.process_iter()}
 args=['open','-n','-a',str(app)]
 if a.launcher:args+=['--env','BISTRO_LAUNCHER_CONFIG='+str(Path(a.launcher).resolve())]
 subprocess.run(args,check=True)
 owner=None
 for _ in range(100):
  for proc in psutil.process_iter(['pid','exe']):
   if proc.pid not in before and proc.info['exe']==str(exe):owner=proc;break
  if owner:break
  time.sleep(.1)
 if owner is None:raise RuntimeError('Launched process not found')
 samples=[]
 try:
  time.sleep(a.warmup)
  owner.cpu_percent(None)
  for _ in range(10):
   time.sleep(1)
   procs={owner.pid:owner}
   for c in owner.children(recursive=True):procs[c.pid]=c
   if macmon._RESPONSIBILITY and macmon._RESPONSIBILITY(owner.pid)==owner.pid:
    for proc in psutil.process_iter(['pid','name']):
     if proc.info['name'] in macmon._WEBKIT_ROLES and macmon._RESPONSIBILITY(proc.pid)==owner.pid:procs[proc.pid]=proc
   rows=[]
   for pid,proc in procs.items():
    try:
     data=macmon.process_usage(pid);rows.append(dict(pid=pid,name=proc.name(),**data))
    except psutil.Error:pass
   samples.append({'rows':rows,'footprint_mib':sum(r.get('footprint_gb',0) for r in rows)*1024,'rss_mib':sum(r.get('rss_gb',0) for r in rows)*1024,'cpu_all_cores_pct':owner.cpu_percent(None)/psutil.cpu_count()})
 finally:
  # Only the app instance launched above, identified by PID and creation time.
  if owner.is_running():owner.terminate()
  try:owner.wait(timeout=8)
  except psutil.TimeoutExpired:owner.kill();owner.wait(timeout=4)
 result={'app':str(app),'warmup_s':a.warmup,'samples':samples,'summary':{'median_footprint_mib':statistics.median(s['footprint_mib'] for s in samples),'median_rss_mib':statistics.median(s['rss_mib'] for s in samples),'processes':len(samples[-1]['rows'])}}
 Path(a.output).write_text(json.dumps(result,indent=2));print(json.dumps(result['summary']))
if __name__=='__main__':main()

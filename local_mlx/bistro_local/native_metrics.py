"""Small monitor collector; imports no UI or model frameworks. EOF stops sampling."""
from __future__ import annotations
import json,os,sys,tempfile,threading,time


def probe_speed(folder,stop,mb=32):
 """The monitor's bounded temporary write/read probe, with cancellation cleanup."""
 import fcntl
 os.makedirs(folder,exist_ok=True)
 handle,path=tempfile.mkstemp(prefix='.bistro-speedprobe-',dir=folder);os.close(handle);fd=None
 try:
  buf=os.urandom(8<<20);fd=os.open(path,os.O_WRONLY|os.O_TRUNC)
  if hasattr(fcntl,'F_NOCACHE'):fcntl.fcntl(fd,fcntl.F_NOCACHE,1)
  start=time.perf_counter();written=0
  for _ in range(max(1,mb//8)):
   if stop.is_set():return None
   view=memoryview(buf)
   while view:
    n=os.write(fd,view);written+=n;view=view[n:]
  os.fsync(fd);os.close(fd);fd=None;write=written/1e6/(time.perf_counter()-start)
  if stop.is_set():return None
  fd=os.open(path,os.O_RDONLY)
  if hasattr(fcntl,'F_NOCACHE'):fcntl.fcntl(fd,fcntl.F_NOCACHE,1)
  start=time.perf_counter();read=0
  while not stop.is_set():
   chunk=os.read(fd,8<<20)
   if not chunk:break
   read+=len(chunk)
  return None if stop.is_set() else (write,read/1e6/(time.perf_counter()-start))
 finally:
  if fd is not None:os.close(fd)
  from pathlib import Path
  Path(path).unlink(missing_ok=True);Path(path).with_name('._'+Path(path).name).unlink(missing_ok=True)


def allocated(folder,stop):
 """Real allocated bytes, with a cancellation point at each directory."""
 total=0
 for root,_dirs,files in os.walk(folder):
  if stop.is_set():return None
  for name in files:
   try:
    info=os.lstat(os.path.join(root,name))
    if not __import__('stat').S_ISLNK(info.st_mode):total+=getattr(info,'st_blocks',0)*512
   except OSError:pass
 return total

def main():
 from . import headroom,macmon,paths,statefiles
 stop=threading.Event()
 details={};lock=threading.Lock()
 def collect():
  while not stop.is_set():
   values={};settings=paths.settings();speeds=dict(settings.get('disk_speed',{}));seen=set()
   for kind,folder in (('root',paths.ROOT),('fast',paths.FAST)):
    if stop.is_set():return
    volume=paths.volume_of(folder)
    prior=speeds.get(volume) or []
    stale=len(prior)<3 or time.time()-prior[2]>=60
    if volume not in seen and stale:
     seen.add(volume)
     try:
      speed=probe_speed(str(folder),stop)
      if speed:speeds[volume]=[*speed,time.time()]
     except OSError:pass
     finally:
      import ctypes,gc
      gc.collect()
      try:ctypes.CDLL(None).malloc_zone_pressure_relief(None,0)
      except (AttributeError,OSError):pass
    values[kind]={'path':str(folder),'allocated_bytes':allocated(folder,stop),'budget_gb':paths.budget(kind),'speed':speeds.get(volume)}
   if stop.is_set():return
   try:paths.save_settings(disk_speed=speeds)
   except OSError:pass
   with lock:details.clear();details.update(values)
   if stop.wait(60):return
 def eof():
  for _ in sys.stdin:pass
  stop.set()
 threading.Thread(target=eof,daemon=True).start()
 collector=threading.Thread(target=collect,name='bistro-native-monitor-details');collector.start()
 while not stop.is_set():
  try:
   s=macmon.MON.sample()
   s['runtime']=statefiles.read(paths.SETTINGS_DIR/'execution-metrics.json')
   s['folders']={k:str(v) for k,v in [('root',paths.ROOT),('fast',paths.FAST)]}
   with lock:s['storage']=dict(details)
   try:s['fit']=headroom.host()
   except (OSError,ValueError,KeyError):s['fit']={}
   print(json.dumps(s,default=str),flush=True)
  except (BrokenPipeError,OSError):stop.set();break
  stop.wait(2)
 stop.set();collector.join()
if __name__=='__main__':main()

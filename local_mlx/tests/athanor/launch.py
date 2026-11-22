"""Isolated R9be page launcher; uses the R8 bootstrap without modifying its owners."""
import signal
from bistro_local.lean import server
from bistro_local import agent_link
agent_link.install_routes(server)
def stop(*args):
    from bistro_local.merge import jobs
    for job,p in list(jobs._PROCS.items()):
        if p.poll() is None: jobs.stop(job)
    agent_link.close();server.shutdown();raise SystemExit(0)
signal.signal(signal.SIGTERM,stop)
server.main()

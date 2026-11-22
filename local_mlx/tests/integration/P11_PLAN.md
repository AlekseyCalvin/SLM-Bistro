# P11 implementation plan

Goal: every local training entry uses the isolated jobs runner; the idle host reports its subject and registers its final artifact once.

1. Fix workspace runtime merging and preserve inference state across training. Add framework-free, finite-weight artifact validation and resolve retained quantized selections.
2. Route classic callbacks and run_lora through jobs.start/stop with RunSpec translation; keep STOP independent of the execution worker.
3. Add training input leases at the process boundary, including references, load-event relay, portable metadata and parent cleanup after forced STOP.
4. Register only terminal final artifact paths and publish jobs/training/runtime changes. Prove with isolated integration tests and real run.sh HTTP MLX/MPS start/STOP on 7876 under the GPU lease.
5. Record commands, payload evidence, changed files and limitations in P11 Status. Do not edit concurrent owners' paths or environments.

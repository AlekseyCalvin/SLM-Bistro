# Train → merge → use Implementation Plan

Goal: select and merge a successful run's best saved checkpoint, preserve its trained precision, register it and expose page actions.
Architecture: the existing child owns model work and its GPU lease; stdlib host helpers validate disk consent, register artifacts and restore the previous inference subject. The ATELIER page uses ordinary registry fields and existing SALON entry points.

1. Verify interrupted sources and read the current contract. Preserve other packages' changes.
2. Add output controls, checkpoint selection, precision-aware MLX / PEFT merging, disk consent and scoped uploads. Keep unsuccessful and stopped runs out of auto-merge.
3. Release the host inference worker before local training; restore its selection and runtime after its child closes. Register the merged model with a distinct name.
4. Add finish actions to the run panel and a low-space continuation action.
5. Run host-light tests and real small-model MLX / MPS page flows under the shared accelerator lease; save compact evidence and stop all owned processes.
6. Append measured results and ownership handoffs to the round-2 contract.

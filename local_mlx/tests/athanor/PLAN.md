# R9be execution plan

Keep R9's modules and child-job architecture. Own only merge/, the ATHANOR ops extension, tests/athanor/ and the appended R9be Status.

1. Reproduce parser, selector, output-preservation, job and comparison defects in focused unittest cases.
2. Fix those cases in place; test all nine operations against tiny random safetensors, both Linear and GPT-2 Conv1D layouts, shard preservation and byte hashes.
3. Build and validate configurations for every installed MergeKit method, including gradients, tokenizer and slices. Validate runtime contracts before work.
4. Harden child identities, incremental events, STOP escalation, failure cleanup and artifact registration. Expose named ops through the existing R8 permission boundary.
5. Run a scripted LLM loop without provider calls. Replay a cached-model edit and real MergeKit merge through the existing page under the shared model lease; exercise CLI/MCP and inspect artifacts.
6. Retain concise receipts and screenshots in tests/athanor, stop owned processes, remove scratch artifacts, and append every API shape and remaining handoff to Status R9be.

"""ATHANOR · MERGE & WEIGHTS: model merging on MergeKit and weight-space programming.

Weight-space programming changes a model by editing its tensors directly, with no training: mixing in a donor, scaling,
zeroing heads, skipping layers, adding a concept direction to the residual stream as a rank-one edit, or projecting a
direction out of a layer's output. The rule language follows webWeightSpace (Vishal Mysore); the hash-checked edit
manifest follows the Astra edit release of Qwen3.5-0.8B (Takehi et al., "Sparks of Weight-Space Programming"); the
agent loop follows iWSP (Singh et al., weight-space-programming-autoresearch), where an LLM writes the edit, reads
the scores and revises it.

Modules:
  names.py   tensor names → canonical `layers.N.…` paths; selectors
  wsl.py     the rule language: parse and apply a program to safetensors weights
  probe.py   forward passes: concept directions, greedy comparison, next-token KL
  mk.py      MergeKit: configuration from fields, run, output
  agent.py   an external LLM proposes programs, reads results, revises
  jobs.py    child-process jobs with an event file each (the host never imports torch)
  api.py     HTTP routes for the page; __main__ is the command line for CLI agents
"""

"""Model pruning: the weight-space way to make a model smaller, with healing recipes. ATHANOR job kind `prune`.

Depth pruning removes whole blocks by a measured redundancy score (ShortGPT block influence; Gromov et al. angular
distance), Wanda removes individual weights by |W|·‖X‖, and expert pruning drops the least-used MoE experts (REAP).
A finished depth prune offers a healing recipe as an ATELIER run; a compare job shows original / pruned / healed side
by side. The host never imports torch: only `registry` and `estimate` are host-safe; the rest runs in job children.
"""

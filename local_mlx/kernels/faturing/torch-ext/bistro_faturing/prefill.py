"""Host-only routing for the contiguous fresh-prefill path."""


def is_fresh_prefill(metadata):
    if metadata.max_query_len <= 1 or metadata.causal is not True:
        return False
    if metadata.mm_req_doc_ranges or metadata.rswa_prefix_lens is not None:
        return False
    seq_lengths = metadata.seq_lens_cpu_upper_bound
    prefilling = metadata.is_prefilling
    if seq_lengths is None or prefilling is None:
        return False
    q_starts = metadata.query_start_loc_cpu
    if any(t.device.type != "cpu" for t in (seq_lengths, prefilling, q_starts)):
        return False
    if len(seq_lengths) != len(prefilling) or len(q_starts) != len(seq_lengths) + 1:
        return False
    q_lengths = q_starts.diff()
    return bool(prefilling.all() and (q_lengths > 0).all() and (q_lengths == seq_lengths).all()
                and q_starts[0] == 0 and q_starts[-1] == metadata.num_actual_tokens)

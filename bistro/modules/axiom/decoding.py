"""Decoding safeguards for Axiom-1: repetition and frequency penalties, no-repeat-n-gram blocking, min/max reply
length, stop tokens.

Every rule looks only at the reply generated so far, never at the prompt, so a reply may reuse the user's words
("What is the capital of France?" -> "The capital of France is Paris."). Penalties skip `exempt` tokens (punctuation,
whitespace, specials): charging "." and "\\n" per use pushes a small model into run-on text.
"""
import re
from dataclasses import dataclass, fields

import torch


@dataclass
class DecodeConfig:
    temperature: float = 0.7        # <= 0: greedy
    top_p: float = 0.9
    top_k: int = 0                  # 0 = off
    repetition_penalty: float = 1.0  # CTRL rule on tokens already in the reply: logit / r if > 0, logit * r if < 0
    frequency_penalty: float = 0.0  # logit -= f * (times the token is already in the reply)
    no_repeat_ngram: int = 0        # ban a token that would repeat an n-gram of the reply; 0 = off
    min_new: int = 0                # stop tokens are banned until the reply has this many tokens
    max_new: int = 300

    def replace(self, **kw):
        return DecodeConfig(**{f.name: getattr(self, f.name) for f in fields(self)} | kw)


# Tuned with eval_chat.py --sweep (rd_coherence.md §4). Lower temperature read more fluent to the judge but made replies
# generic (at 0.3, 41/68 replies opened alike; greedy: 6/68 and loops); the penalties keep repetition at zero.
RECOMMENDED = DecodeConfig(temperature=0.5, top_p=0.9, repetition_penalty=1.15, no_repeat_ngram=4, min_new=2, max_new=300)


def default_exempt(tok):
    """bool [V]: special tokens and tokens with no letter or digit (punctuation, spaces, newlines)."""
    V = tok.get_vocab_size()
    special = {i for s, i in tok.get_vocab().items() if s.startswith("<|") and s.endswith("|>")}
    return torch.tensor([i in special or not re.search(r"\w", tok.decode([i])) for i in range(V)])


def process(logits, reply, cfg, stop=(), exempt=None):
    """logits [V] for the next token, reply = token ids generated so far -> adjusted float logits (a new tensor)."""
    logits = logits.float().clone()
    prev = torch.tensor(reply, dtype=torch.long, device=logits.device)
    if exempt is not None and len(prev):
        prev = prev[~exempt.to(logits.device)[prev]]
    if len(prev) and (cfg.repetition_penalty != 1.0 or cfg.frequency_penalty):
        counts = torch.bincount(prev, minlength=len(logits)).float()
        seen = counts > 0
        r = cfg.repetition_penalty
        logits[seen] = torch.where(logits[seen] > 0, logits[seen] / r, logits[seen] * r)
        logits -= cfg.frequency_penalty * counts
    n = cfg.no_repeat_ngram
    if n and len(reply) >= n:
        tail = reply[len(reply) - n + 1:] if n > 1 else []
        banned = [reply[i + n - 1] for i in range(len(reply) - n + 1) if reply[i:i + n - 1] == tail]
        logits[banned] = -float("inf")
    if len(reply) < cfg.min_new and stop:
        logits[list(stop)] = -float("inf")
    return logits


def sample(logits, cfg, gen=None):
    if cfg.temperature <= 0:
        return int(logits.argmax())
    p = (logits / cfg.temperature).softmax(-1)
    if cfg.top_k:
        p[p < p.topk(cfg.top_k).values[-1]] = 0
    sp, si = p.sort(descending=True)
    sp[(sp.cumsum(0) - sp) > cfg.top_p] = 0
    return int(si[torch.multinomial(sp, 1, generator=gen)])


@torch.no_grad()
def generate(model, prompt, cfg, stop=(), exempt=None, gen=None, max_ctx=1024):
    """Yield reply token ids one at a time (streaming); the stop token, if one is produced, is yielded last.
    Same model calls as axiom.lm.generate: AXIOM decodes from its recurrent state, the Transformer re-reads its context."""
    model.eval()
    axiom = bool(model.law_layers())
    dev = model.emb.weight.device
    x = torch.tensor([prompt], device=dev)
    states, reply = None, []
    for _ in range(cfg.max_new):
        if not axiom:
            logits, _, _ = model(x[:, -max_ctx:])
        elif states is None:
            logits, _, states = model(x)
        else:
            logits, _, states = model(x[:, -1:], states)
        t = sample(process(logits[0, -1], reply, cfg, stop, exempt), cfg, gen)
        reply.append(t)
        x = torch.cat([x, torch.tensor([[t]], device=dev)], 1)
        yield t
        if t in stop:
            return

"""Measurements for the weight formats offered in the deck.

Each row names the checkpoint, the metric and the run it came from. A format without a row is offered without a
claim; nothing here is extrapolated from a different model or a different machine.

The MLX rows are `tests/gpu/e2_quant_matrix.py` on `HuggingFaceTB/SmolLM2-135M` (Apple M3, 2026-11-26): KL in nats
per token over 32 teacher-forced continuation positions against the float model, top-1 agreement over those
positions, and decode tok/s over 48 cached steps after a 48-token prompt. The full table is in
`docs/plans/2026-11-25-big-gpu/runs/e2.json`.
"""
from __future__ import annotations

MEASURED: dict[str, dict] = {
    "mlx q2": dict(quality="KL 13.03 · top-1 0% · SmolLM2-135M", speed="156 tok/s · M3 · SmolLM2-135M"),
    "mlx q3": dict(quality="KL 1.70 · top-1 20% · SmolLM2-135M", speed="133 tok/s · M3 · SmolLM2-135M"),
    "mlx q4": dict(quality="KL 0.396 · top-1 60% · SmolLM2-135M", speed="220 tok/s · M3 · SmolLM2-135M"),
    "mlx q5": dict(quality="KL 0.057 · top-1 73% · SmolLM2-135M", speed="166 tok/s · M3 · SmolLM2-135M"),
    "mlx q6": dict(quality="KL 0.020 · top-1 80% · SmolLM2-135M", speed="147 tok/s · M3 · SmolLM2-135M"),
    "mlx q8": dict(quality="KL 0.004 · top-1 100% · SmolLM2-135M", speed="164 tok/s · M3 · SmolLM2-135M"),
    "mlx q4-g32": dict(quality="KL 0.183 · top-1 73% · SmolLM2-135M", speed="182 tok/s · M3 · SmolLM2-135M"),
    "mlx q4-g128": dict(quality="KL 0.068 on the matrices it covers · top-1 87%",
                        speed="138 tok/s · M3 · only 576-wide rows divide by 128"),
    "mlx mxfp4": dict(quality="KL 0.944 · top-1 40% · SmolLM2-135M", speed="223 tok/s · M3 · SmolLM2-135M"),
    "mlx mxfp8": dict(quality="KL 0.027 · top-1 87% · SmolLM2-135M", speed="130 tok/s · M3 · SmolLM2-135M"),
    "mlx nvfp4": dict(quality="KL 0.292 · top-1 73% · SmolLM2-135M", speed="171 tok/s · M3 · SmolLM2-135M"),
    "mlx mixed_2_6": dict(quality="KL 12.22 · top-1 0% · SmolLM2-135M", speed="222 tok/s · M3 · SmolLM2-135M"),
    "mlx mixed_3_4": dict(quality="KL 1.12 · top-1 40% · SmolLM2-135M", speed="283 tok/s · M3 · SmolLM2-135M"),
    "mlx mixed_3_6": dict(quality="KL 0.991 · top-1 33% · SmolLM2-135M", speed="286 tok/s · M3 · SmolLM2-135M"),
    "mlx mixed_4_6": dict(quality="KL 0.343 · top-1 60% · SmolLM2-135M", speed="271 tok/s · M3 · SmolLM2-135M"),
    "mlx dyn4": dict(quality="KL 0.270 · top-1 53% · SmolLM2-135M", speed="214 tok/s · M3 · 6 s calibration"),
    "mlx dyn6": dict(quality="KL 0.014 · top-1 80% · SmolLM2-135M", speed="190 tok/s · M3 · 6 s calibration"),
    "mlx gptq4": dict(quality="KL 0.219 · top-1 73% · SmolLM2-135M", speed="306 tok/s · M3 · 48 s calibration"),
    "mlx awq4": dict(quality="KL 0.155 · top-1 73% · SmolLM2-135M", speed="312 tok/s · M3 · 18 s calibration"),
    "mlx dwq4": dict(quality="KL 0.404 · top-1 60% · SmolLM2-135M", speed="216 tok/s · M3 · one short run"),
    "mlx turbo2": dict(quality="KL 5.36 · top-1 7% · SmolLM2-135M", speed="155 tok/s · M3 · rebuilt as float"),
    "mlx turbo3": dict(quality="KL 0.820 · top-1 53% · SmolLM2-135M", speed="183 tok/s · M3 · rebuilt as float"),
    "mlx turbo4": dict(quality="KL 0.182 · top-1 73% · SmolLM2-135M",
                       speed="167 tok/s · M3 · 114 MB stored against 269 MB float"),
    "mps_int4": dict(quality="KL 0.17 nats/token · Qwen2.5-0.5B · fp16",
                     speed="1.4× fp16 decode · M3 · 497 MB against 988 MB"),
    "mps_int4-g32": dict(quality="KL 0.10 nats/token · Qwen2.5-0.5B · fp16",
                         speed="0.84× fp16 decode · M3 · the extra scales cost more than they save"),
    "mps_int4-g128": dict(quality="KL 0.20 nats/token · Qwen2.5-0.5B · fp16",
                          speed="1.6× fp16 decode · M3 · 474 MB against 988 MB"),
    "Q4_K_M": dict(quality="Mean KLD 0.0094 against f16 · 512-token chunks · SmolLM2-135M",
                   speed="237 tok/s decode · M3 · 105 MB file against 271 MB f16"),
    "dynamic_int8": dict(quality="KL 0.353 · top-1 73% · SmolLM2-135M CPU", speed="24–62 tok/s CPU under load"),
    "dynamic_int4": dict(quality="KL 0.264 · top-1 67% · SmolLM2-135M CPU", speed="60–97 tok/s CPU · KleidiAI"),
    "int4_weight_only": dict(quality="KL 0.269 · top-1 73% · SmolLM2-135M CPU", speed="27–38 tok/s CPU"),
    "int8_weight_only": dict(quality="KL 0.004 · top-1 93% · SmolLM2-135M CPU", speed="50–60 tok/s CPU"),
    "quanto_int8": dict(quality="KL 0.0035 · top-1 93% · SmolLM2-135M", speed="42 tok/s CPU · 69 tok/s MPS"),
    "quanto_int4": dict(quality="KL 0.272 · top-1 60% · SmolLM2-135M CPU",
                        speed="11 tok/s CPU · the 4-bit MPS extension does not build here"),
}


def for_format(value: str) -> dict:
    return dict(MEASURED.get(value) or {})

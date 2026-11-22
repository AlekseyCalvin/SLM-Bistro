"""Test-only measurement enrichment; never imported by the product runtime."""
import os

if os.environ.get('R12_MEMORY_PROBE') == '1':
    from bistro_local.headroom import TrainingGovernor
    from bistro_local import macmon

    original_sample = TrainingGovernor.sample

    def sample(self, clear=False):
        value = original_sample(self, clear)
        usage = macmon.process_usage()
        if usage.get('footprint_known'):
            value['footprint_bytes'] = round(usage['footprint_gb'] * (1 << 30))
            value['footprint_basis'] = usage['source']
        return value

    TrainingGovernor.sample = sample

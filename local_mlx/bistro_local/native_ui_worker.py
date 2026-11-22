"""On-demand native UI operations. JSON-lines protocol; no web server.

Native controls retain all ordinary dial values. The worker retains backend states,
models, analysis objects and services for as long as the existing lifecycle needs them.
"""
from __future__ import annotations
import asyncio
import json
import os
import sys
import threading
from pathlib import Path


def main():
    # Reuse the canonical validated handlers and lifecycle, including generator streaming.
    from .ui_host import backend_worker
    backend_worker()

if __name__ == '__main__':
    main()

"""Load only Bistro's source packages into a model environment, without importing the UI's library directory."""
from __future__ import annotations

import argparse
import importlib.util
import runpy
import sys
from pathlib import Path


def package(name, directory):
    directory = Path(directory)
    spec = importlib.util.spec_from_file_location(name, directory / "__init__.py",
                                                 submodule_search_locations=[str(directory)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--bistro", default="")
    args = parser.parse_args()
    package("bistro_local", args.source)
    if args.bistro:
        package("bistro", args.bistro)
    runpy.run_module("bistro_local.native_worker", run_name="__main__")


if __name__ == "__main__":
    main()

"""Local CLI routing for the unified runtime builder."""
def main():
    import sys
    from ..runtime_updates import local_policy
    local_policy()
    if len(sys.argv)>1 and sys.argv[1]=='layers':
        sys.argv.pop(1)
        from bistro_local.lean.build_runtime import main as build
        return build()
    from bistro_local.cli import main as run
    return run()

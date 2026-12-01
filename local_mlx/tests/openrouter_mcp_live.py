#!/usr/bin/env python3
"""Live local MCP v2 connection and registry call used by remote chat tools."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
APPROVED = Path("/private/var/folders/tf/_j_mcw0d25q0chsg8hnwpp380000gp/T/opencode")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--receipt", default=str(ROOT / "scratchpad" / "runs" / "or-a-mcp.json"))
    args = ap.parse_args()
    APPROVED.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="or-a-mcp-", dir=APPROVED) as td:
        root = Path(td)
        os.environ.update(BISTRO_SETTINGS_DIR=str(root / "settings"), BISTRO_LOCAL_ROOT=str(root / "data"),
                          BISTRO_WORK_DIR=str(root / "work"), PYTHONDONTWRITEBYTECODE="1")
        server = root / "server.py"
        server.write_text(
            'from mcp.server.mcpserver import MCPServer\n'
            'mcp = MCPServer("or-a-live")\n'
            '@mcp.tool()\n'
            'def ping(value: str) -> str:\n'
            '    return "MCP_LIVE_OK:" + value\n'
            'if __name__ == "__main__":\n'
            '    mcp.run(transport="stdio")\n', encoding="utf-8")
        from bistro_local import mcp_runtime as mcp
        from bistro_local.extensions import REGISTRY

        connection = mcp.MANAGER.connect("or-a-live", {"command": sys.executable, "args": [str(server)], "timeout": 20})
        try:
            names = [tool["name"] for tool in connection.tools]
            connection.enable(names)
            result = REGISTRY.call(mcp.tool_name("or-a-live", "ping"), {"value": "OR_A_MCP_OK"})
            receipt = {"ok": "MCP_LIVE_OK:OR_A_MCP_OK" in result, "tools": names,
                       "registered": sorted(REGISTRY.names()), "result": result}
        finally:
            mcp.MANAGER.close()
    target = Path(args.receipt)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

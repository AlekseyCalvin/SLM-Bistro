"""Prepare an owned AnyLanguageModel build copy for the actual FoundationModels SDK, without editing the source.

The downloaded checkout assumes API names not present in this Mac's 26.4 SDK. Remote providers, macros and
dynamic JSON schemas remain unchanged. The compatibility receipt records exact input/output source hashes.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess


def prepare(source, destination, modern_gemini=False):
    source, destination = Path(source).resolve(), Path(destination).absolute()
    if destination.exists():
        raise ValueError("Choose an empty destination for the private build copy")
    sdk = Path(subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip())
    modules = sdk / "System/Library/Frameworks/FoundationModels.framework/Modules/FoundationModels.swiftmodule"
    interface = next(modules.glob("arm64e-apple-macos.swiftinterface"))
    api = interface.read_text()
    shutil.copytree(source, destination, ignore=shutil.ignore_patterns(".build", ".git", "__pycache__", "._*"))
    target = destination / "Sources/AnyLanguageModel/Models/SystemLanguageModel.swift"
    original = target.read_text()
    text, changes = original, []
    def replace(old, new, description):
        nonlocal text
        if old not in text:
            raise ValueError("Source drift: cannot safely apply SDK compatibility change: " + description)
        text = text.replace(old, new)
        changes.append(description)
    if "get async throws" in api[api.index("var contextSize"):api.index("var contextSize") + 100] and \
            "public var contextSize: Int {\n                systemModel.contextSize\n            }" in text:
        replace("public var contextSize: Int {\n                systemModel.contextSize\n            }",
                "public var contextSize: Int {\n                get async throws { try await systemModel.contextSize }\n            }",
                "Match the SDK's async throwing context-size getter")
    if "func tokenUsage(" in api and "func tokenCount(" not in api and "systemModel.tokenCount(for:" in text:
        for value in ("prompt.promptRepresentation.toFoundationModels()", "instructions.toFoundationModels()", "Array(transcript)"):
            replace(f"try await systemModel.tokenCount(for: {value})",
                    f"(try await systemModel.tokenUsage(for: {value})).tokenCount", "Use SDK tokenUsage for " + value)
        replace("try await systemModel.tokenCount(for: tools.toFoundationModels())",
                '(try await systemModel.tokenUsage(for: FoundationModels.Instructions(""), tools: tools.toFoundationModels())).tokenCount',
                "Count tool definitions with the SDK's tools overload")
        replace("try await systemModel.tokenCount(for: FoundationModels.GenerationSchema(schema))",
                'throw NSError(domain: "Bistro.AnyLanguageModel.SDKCompatibility", code: 1, userInfo: '
                '[NSLocalizedDescriptionKey: "This FoundationModels SDK has no standalone schema-token-count API"])',
                "Keep standalone Apple schema token counting explicitly unsupported on this SDK")
    # The package already has a pre-null-SDK representation path. Select it when this SDK declares no null node.
    dynamic = api[api.index("public struct DynamicGenerationSchema"):]
    dynamic = dynamic[:dynamic.index("public struct GenerationID")]
    if not re.search(r"\bstatic\s+(var|let|func)\s+null\b", dynamic) and "return .null" in text:
        replace("#if compiler(>=6.3) && !os(tvOS)\n", "#if compiler(>=6.3) && !os(tvOS) && BISTRO_FOUNDATION_NULL_SCHEMA\n",
                "Use the package's existing no-null-node path; no null node is declared in this SDK")
    target.write_text(text)
    receipt = {"sdk": str(sdk), "source": str(source), "changes": changes,
               "input_sha256": hashlib.sha256(original.encode()).hexdigest(),
               "output_sha256": hashlib.sha256(text.encode()).hexdigest()}
    if modern_gemini:
        target = destination / "Sources/AnyLanguageModel/Models/GeminiLanguageModel.swift"
        original = target.read_text()
        old = ('let schema = try convertSchemaToGeminiFormat(schema)\n'
               '        generationConfig["responseMimeType"] = .string("application/json")\n'
               '        generationConfig["responseSchema"] = try JSONValue(schema)')
        new = ('generationConfig["responseMimeType"] = .string("application/json")\n'
               '        generationConfig["responseJsonSchema"] = try schema.jsonValue(constantsAsEnums: false)')
        if old not in original:
            raise ValueError("Gemini provider source changed; inspect its schema encoding before applying this adapter")
        text = original.replace(old, new).replace('generationConfig["responseSchema"] = try JSONValue(schema)',
                                                'generationConfig["responseJsonSchema"] = try JSONValue(schema)')
        target.write_text(text)
        receipt["gemini_json_schema"] = {"input_sha256": hashlib.sha256(original.encode()).hexdigest(),
                                          "output_sha256": hashlib.sha256(text.encode()).hexdigest()}
        changes.append("Opt-in modern Gemini responseJsonSchema retains closed objects, const and recursive refs")
    (destination / "bistro-sdk-compat.json").write_text(json.dumps(receipt, indent=2))
    return receipt


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("destination")
    p.add_argument("--modern-gemini", action="store_true", help="Preserve full typed schemas via responseJsonSchema")
    args = p.parse_args()
    print(json.dumps(prepare(args.source, args.destination, args.modern_gemini), indent=2))

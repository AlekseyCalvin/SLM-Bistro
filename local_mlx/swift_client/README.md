# Swift client

This executable uses Hugging Face's **actual AnyLanguageModel package**, including its `@Generable` macro and
dynamic generation schema API, against Bistro's local endpoints. It requires Swift 6.3 and macOS 26.

```bash
BISTRO_ANYLANGUAGEMODEL_PATH=/absolute/path/to/AnyLanguageModel swift build --package-path local_mlx/swift_client
BISTRO_BASE_URL=http://127.0.0.1:8000 BISTRO_MODEL=your-loaded-model \
  swift run --package-path local_mlx/swift_client bistro-swift-client gemini
```

Modes are `openai`, `responses`, `anthropic`, `gemini`, `ollama` and `all`. Set `BISTRO_API_KEY` for keyed endpoints.
Ollama's provider has no key parameter, so `all`/`ollama` needs a loopback-only server without a key or a transport
that supplies the header. The example asks for a constant string twice: once with a Swift type and once with a
runtime schema. These are contract checks, not model-quality evaluations. No weights are downloaded by the client.
The dependency is local when explicitly selected; otherwise SwiftPM resolves the upstream main branch and writes
the selected revisions to `Package.resolved`. Retain that file for replayable builds.

The downloaded AnyLanguageModel source had SDK-name mismatches on this Mac: `contextSize` is async/throwing,
and token counts come from `tokenUsage(...).tokenCount`. The helper prepares a private source copy that follows
the installed FoundationModels SDK. It never edits the original. A standalone Apple schema-token-count method
has no SDK equivalent and explicitly throws; unavailable null-schema nodes use the package's existing fallback.

```bash
local_mlx/.venv/bin/python local_mlx/swift_client/prepare_sdk_compat.py \
  AnyLanguageModel /your/build-folder/AnyLanguageModel --modern-gemini
BISTRO_ANYLANGUAGEMODEL_PATH=/your/build-folder/AnyLanguageModel \
  swift build --package-path local_mlx/swift_client -c release --jobs 2
```

`--modern-gemini` is an opt-in transport adapter for current Gemini/Bistro endpoints. It sends the complete
`responseJsonSchema`, preserving closed objects, constants and recursive definitions. The upstream legacy
`responseSchema` conversion omits closed-object constraints. With a tiny random model, that allowed an unfinished
extra property while Swift's partial decoder still returned the expected field. The actual interoperability
check therefore requires ten complete raw JSON responses with normal finishes as well as Swift's typed values.

`dist/bistro-swift-client` is the compiled arm64 example (7.1 MB), with dependency license notices and a source-hash
compatibility receipt. It was tested against all five local HTTP dialects with both `@Generable` and runtime
`DynamicGenerationSchema`. This checks typed contracts; tools/media streaming and Apple's on-device model still
need their separate coverage. The temporary compiler cache and source copies are not part of the app runtime.

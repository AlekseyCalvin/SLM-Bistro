import Foundation
import AnyLanguageModel

@Generable
struct ColorAnswer {
    @Guide(.constant("red")) var answer: String
}

func check<M: LanguageModel>(_ name: String, _ model: M) async throws {
    let options = GenerationOptions(temperature: 0, maximumResponseTokens: 64)
    let session = LanguageModelSession(model: model)
    let typed = try await session.respond(to: "Name a color.", generating: ColorAnswer.self, options: options)
    guard typed.content.answer == "red" else { throw ClientError.invalid(name + " typed result") }

    let dynamic = DynamicGenerationSchema(name: "Color", properties: [
        .init(name: "answer", schema: .init(type: String.self, guides: [.constant("red")]))
    ])
    let schema = try GenerationSchema(root: dynamic, dependencies: [])
    let second = LanguageModelSession(model: model)
    let result = try await second.respond(to: "Name a color.", schema: schema, options: options)
    let color = try result.content.value(String.self, forProperty: "answer")
    guard color == "red" else { throw ClientError.invalid(name + " dynamic result") }
    print("\(name): typed=\(typed.content.answer) dynamic=\(color) tokens=\(typed.usage.totalTokenCount)")
}

enum ClientError: Error { case invalid(String) }

let env = ProcessInfo.processInfo.environment
let base = URL(string: env["BISTRO_BASE_URL"] ?? "http://127.0.0.1:8000")!
let model = env["BISTRO_MODEL"] ?? "tiny-local-test"
let key = env["BISTRO_API_KEY"] ?? "none"
let which = CommandLine.arguments.dropFirst().first ?? "all"
if which == "all" || which == "openai" {
    try await check("OpenAI", OpenAILanguageModel(baseURL: base.appendingPathComponent("v1"), apiKey: key, model: model))
}
if which == "all" || which == "responses" {
    try await check("Open Responses", OpenResponsesLanguageModel(baseURL: base.appendingPathComponent("v1"), apiKey: key, model: model))
}
if which == "all" || which == "anthropic" {
    try await check("Anthropic", AnthropicLanguageModel(baseURL: base, apiKey: key, model: model))
}
if which == "all" || which == "gemini" {
    try await check("Gemini", GeminiLanguageModel(baseURL: base, apiKey: key, model: model))
}
if which == "all" || which == "ollama" {
    // Ollama's provider has no key argument; use an unkeyed loopback-only test server for this mode.
    try await check("Ollama", OllamaLanguageModel(baseURL: base, model: model))
}

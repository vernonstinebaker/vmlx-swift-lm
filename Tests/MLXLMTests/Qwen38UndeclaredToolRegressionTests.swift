// Copyright © 2026 Apple Inc.
//
// Ported from fork main ad47689: a Qwen3.8 hallucinated call for an
// undeclared tool must surface through the processor on the pin lane.
// A gated parser would drop it and the raw XML would leak as content.

import MLXLMCommon
import Testing

@Suite("Qwen3.8 undeclared-tool XML surfacing")
struct Qwen38UndeclaredToolRegressionTests {
    @Test("Qwen3.8 XML shell call for an undeclared tool surfaces through the streaming processor")
    func shellCallSurfacesThroughProcessor() throws {
        // LLMServerPlus ships `.surfaceToClient` (MLXGenerationBackend), the
        // client-decides contract of the Phase 53 rejection channel; the
        // processor's own default is `.rejectUndeclared`.
        let processor = ToolCallProcessor(
            format: .xmlFunction,
            tools: [
                [
                    "type": "function",
                    "function": [
                        "name": "read_file",
                        "parameters": ["type": "object"],
                    ] as [String: any Sendable],
                ]
            ],
            toolCallPolicy: .init(authorization: .surfaceToClient))
        let content = """
            <tool_call>
            <function=bash>
            <parameter=command>
            ls -h /Volumes/EnvoyUltra/Programming/Swift/llmserverplus/results && file /Volumes/EnvoyUltra/Programming/Swift/llmserverplus/results/* | head -n 100
            </parameter>
            </function>
            </tool_call>
            """
        _ = processor.processChunk(content)
        #expect(processor.toolCalls.count == 1)
        let toolCall = try #require(processor.toolCalls.first)
        #expect(toolCall.function.name == "bash")
    }

    @Test("a call surfaces even when the request declared no tools at all")
    func noToolsStillSurfaces() throws {
        let processor = ToolCallProcessor(
            format: .qwen35,
            tools: nil,
            toolCallPolicy: .init(authorization: .surfaceToClient))
        _ = processor.processChunk(
            "<tool_call><function=bash><parameter=command>ls</parameter></function></tool_call>")
        #expect(processor.toolCalls.count == 1)
        #expect(processor.toolCalls.first?.function.name == "bash")
    }

    @Test("undeclared shell call surfaces on the qwen35 dialect too")
    func shellCallSurfacesThroughQwen35Dialect() throws {
        let processor = ToolCallProcessor(
            format: .qwen35,
            tools: [
                [
                    "type": "function",
                    "function": [
                        "name": "read_file",
                        "parameters": ["type": "object"],
                    ] as [String: any Sendable],
                ]
            ],
            toolCallPolicy: .init(authorization: .surfaceToClient))
        let content = """
            <tool_call>
            <function=bash>
            <parameter=command>ls -la /tmp</parameter>
            </function>
            </tool_call>
            """
        _ = processor.processChunk(content)
        #expect(processor.toolCalls.count == 1)
        #expect(processor.toolCalls.first?.function.name == "bash")
    }
}

// Host unit tests for Qwen4 frontend (chat template, tokenizer, reasoning/tool-call output
// session), speculation controller widths, and CLI option parsing.
#include "engine/speculation.h"
#include "qwengine/types.h"
#include "serve/cli_common.h"
#include "serve/openai_responses.h"
#include "qa01_guards.h"
#include "text/frontend.h"
#include "text/output_session.h"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace qwengine;

void require(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

void test_reasoning_effort_and_cli() {
    require(parse_reasoning_effort("xhigh") == ReasoningEffort::XHigh, "parse xhigh");
    require(parse_reasoning_effort("high") == ReasoningEffort::High, "parse high");
    require(parse_reasoning_effort("low") == ReasoningEffort::Low, "parse low");
    require(parse_reasoning_effort("off") == ReasoningEffort::None, "parse off");
    require(parse_reasoning_effort("none") == ReasoningEffort::None, "parse none");
    require(reasoning_effort_name(ReasoningEffort::None) == "off", "name off");

    EngineOptions opts;
    const char* argv[] = {"--model-dir", "/tmp/fake", "--prefill-chunk", "512", "--ctx", "8192"};
    int i = 0;
    while (i < 6) {
        std::string_view arg = argv[i++];
        auto val = [&](const char*) { return argv[i++]; };
        require(serve::parse_engine_flag(arg, val, opts), "parse_engine_flag");
    }
    serve::validate_engine_options(opts);
    require(opts.model_dir == "/tmp/fake" && opts.prefill_chunk == 512 && opts.max_context == 8192,
            "parsed EngineOptions");
    std::cout << "  reasoning_effort & cli_common ok\n";
}

void test_speculation_controller() {
    static_assert(engine::SpeculationController::kMaxWidth == 8);
    static_assert(engine::SpeculationController::kMaxLookupDrafts == 7);
    engine::SpeculationController ctrl(engine::SpeculationMode::Auto);
    ctrl.record_step(1, 0.0040, 0.0);
    ctrl.record_step(4, 0.0045, 0.0);
    auto d = ctrl.decide(3, 7, 0.2f);
    require(d.width() >= 1 && d.width() <= 8, "speculation width within 1..8");
    require(d.source == engine::SpecSource::Mtp, "expected MTP when lookup prob is low");
    // Hybrid DFlash2: adaptive intermediate width k=1..7 + recovery probing from plain decode.
    engine::SpeculationController hctrl(engine::SpeculationMode::Auto,
                                        engine::SpeculationController::kMaxDflashDrafts,
                                        engine::SpeculationController::kMaxLookupDrafts,
                                        /*hybrid_offload=*/true);
    hctrl.record_step(1, 0.010, 0.0);
    hctrl.record_step(8, 0.025, 0.0);
    for (int i = 0; i < 40; ++i) hctrl.record_mtp_outcome(7, 1);  // low ~0.5/0.0 acceptance
    auto hd = hctrl.decide(7, 0, 0.0f);
    require(hd.source == engine::SpecSource::Mtp && hd.k < 7,
            "hybrid DFlash2 should adapt down to narrower k instead of dying");
    // Even if forced to None by 0% acceptance, recovery probe must re-test DFlash2.
    for (int i = 0; i < 80; ++i) hctrl.record_mtp_outcome(7, 0);
    bool probed = false;
    for (int i = 0; i < 140; ++i) {
        auto pd = hctrl.decide(7, 0, 0.0f);
        if (pd.probe && pd.source == engine::SpecSource::Mtp) {
            probed = true;
            break;
        }
    }
    require(probed, "hybrid DFlash2 must probe to recover from temporary plain-decode dip");
    std::cout << "  speculation_controller ok\n";
}

// FINAL_LIVE subcase: the tokenizer fixture is a model-repo artifact
// (tokenizer-compat directory). The path comes ONLY from
// QWENGINE_TOKENIZER_DIR — no developer absolute fallback — and is gated by
// qa01_guards.h (a provided path without the FINAL_LIVE allow flag is
// refused before any file is opened). A provided directory that lacks
// tokenizer.json is a hard failure, never a silent skip.
void test_qwen4_frontend(const std::filesystem::path& tok_dir) {
    if (!std::filesystem::exists(tok_dir / "tokenizer.json")) {
        std::cerr << "FAIL: QWENGINE_TOKENIZER_DIR=" << tok_dir.string()
                  << " does not contain tokenizer.json\n";
        std::exit(1);
    }
    auto fe = text::Frontend::load(tok_dir, text::FrontendOptions{{}, 8192});

    // 1. Default (high) reasoning starts in reasoning.
    PromptInput in_high;
    in_high.messages.push_back({ChatRole::User, "Hello!"});
    auto p_high = fe.prepare(in_high);
    require(p_high.starts_in_reasoning, "default reasoning_effort=high should start in reasoning");
    require(p_high.rendered.find("Reasoning effort is set to high.") != std::string::npos,
            "default system prompt should state effort=high");

    // 2. reasoning_effort=off disables thinking.
    PromptInput in_off;
    in_off.messages.push_back({ChatRole::User, "Hello!"});
    in_off.options.reasoning_effort = ReasoningEffort::None;
    auto p_off = fe.prepare(in_off);
    require(!p_off.starts_in_reasoning, "effort=off should not start in reasoning");
    require(p_off.rendered.find("Reasoning effort is set to off.") != std::string::npos,
            "effort=off system prompt mismatch");

    // 3. OutputSession splits </think> and parses <tool_call> even though both are special=true.
    PromptInput in_tool;
    in_tool.messages.push_back({ChatRole::User, "What is the weather in NYC?"});
    in_tool.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}})");
    auto p_tool = fe.prepare(in_tool);
    require(p_tool.starts_in_reasoning, "tool prompt starts in reasoning");

    auto sess = fe.make_output_session(p_tool, StopPolicy{}, OutputOptions{}, ThinkingControlOptions{});
    const std::string sim =
        "Let me check.</think><tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call><|im_end|>";
    auto ids = fe.tokenize_text(sim);
    std::string reasoning, content;
    for (TokenId id : ids) {
        auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 64, FinishReason::OutputLimit);
        for (const auto& delta : sess.commit_preview()) {
            (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
        }
        if (dec.finished()) break;
    }
    auto calls = sess.take_tool_calls();
    require(reasoning == "Let me check.", "reasoning channel mismatch");
    require(calls.size() == 1 && calls[0].name == "get_weather", "tool call parse failed");
    require(calls[0].arguments_json.find("NYC") != std::string::npos, "tool call args mismatch");

    // 4. Explicit temperature=0 clears default non-thinking presence_penalty unless explicitly set.
    {
        SamplingOverrides ov_def{};
        auto r_def = fe.resolve_sampling(ov_def, /*thinking=*/false, 1);
        require(r_def.temperature == 0.7F && r_def.presence_penalty == 1.5F,
                "default non-thinking preset mismatch");
        SamplingOverrides ov_g{};
        ov_g.temperature = 0.0F;
        auto r_g = fe.resolve_sampling(ov_g, /*thinking=*/false, 1);
        require(r_g.temperature == 0.0F && r_g.presence_penalty == 0.0F,
                "explicit temperature=0 should not inherit default presence_penalty");
        SamplingOverrides ov_gp{};
        ov_gp.temperature      = 0.0F;
        ov_gp.presence_penalty = 1.5F;
        auto r_gp = fe.resolve_sampling(ov_gp, /*thinking=*/false, 1);
        require(r_gp.temperature == 0.0F && r_gp.presence_penalty == 1.5F,
                "explicit presence_penalty with temperature=0 must be respected");
    }
    // Verify thinking loop guard ignores diverse reasoning and catches degenerate repeating loops.
    {
        PromptInput pi;
        pi.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "hi"});
        pi.options.reasoning_effort = ReasoningEffort::High;
        auto prepared               = fe.prepare(pi);
        ThinkingControlOptions tc;
        tc.budget = 4096;
        auto sess = fe.make_output_session(prepared, fe.default_stop_policy(), OutputOptions{}, tc);
        // 1) Feed 600 distinct ordinary tokens -> must NOT trigger loop control.
        std::vector<TokenId> diverse;
        diverse.reserve(600);
        for (TokenId id = 100; id < 700; ++id) { diverse.push_back(id); }
        auto d1 = sess.preview_model(diverse, 8192, FinishReason::OutputLimit);
        (void)sess.commit_preview();
        require(d1.continuation == text::ContinuationAction::Decode,
                "diverse thinking tokens must not trigger loop guard");
        // 2) Now feed a 12-token phrase repeated 35 times (420 tokens) -> MUST trigger ApplyTargetControl.
        std::vector<TokenId> loop_block;
        loop_block.reserve(420);
        for (int rep = 0; rep < 35; ++rep) {
            for (TokenId k = 0; k < 12; ++k) { loop_block.push_back(50 + k); }
        }
        auto d2 = sess.preview_model(loop_block, 8192 - 600, FinishReason::OutputLimit);
        (void)sess.commit_preview();
        require(d2.continuation == text::ContinuationAction::ApplyTargetControl,
                "degenerate thinking loop must trigger graceful ApplyTargetControl");
    }
    // 5. Implicit <tool_call> inside <think> (forgotten </think>) must transition cleanly to tool call.
    {
        auto sess = fe.make_output_session(p_tool, fe.default_stop_policy(), OutputOptions{}, ThinkingControlOptions{});
        const std::string sim =
            "I will check NYC weather now:<tool_call>\n<function=get_weather>\n<parameter=city>\nNYC\n</parameter>\n</function>\n</tool_call><|im_end|>";
        auto ids = fe.tokenize_text(sim);
        std::string reasoning, content;
        for (TokenId id : ids) {
            auto dec = sess.preview_model(std::span<const TokenId>(&id, 1), 128, FinishReason::OutputLimit);
            for (const auto& delta : sess.commit_preview()) {
                (delta.channel == OutputChannel::Reasoning ? reasoning : content) += delta.text;
            }
            if (dec.finished()) break;
        }
        auto calls = sess.take_tool_calls();
        require(reasoning.find("NYC weather") != std::string::npos, "implicit tool_call reasoning mismatch");
        require(calls.size() == 1 && calls[0].name == "get_weather",
                "implicit <tool_call> inside <think> must still parse as real tool call");
        require(calls[0].arguments_json.find("NYC") != std::string::npos, "implicit tool_call args mismatch");
    }
    // 6. Premature <|im_end|> inside <think> must trigger ApplyTargetControl instead of output=0 stop.
    {
        PromptInput pi;
        pi.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "hi"});
        pi.options.reasoning_effort = ReasoningEffort::High;
        auto prepared               = fe.prepare(pi);
        auto sess = fe.make_output_session(prepared, fe.default_stop_policy(), OutputOptions{}, ThinkingControlOptions{});
        auto prem = fe.tokenize_text("Halfway through thinking...<|im_end|>");
        auto dec  = sess.preview_model(prem, 512, FinishReason::OutputLimit);
        (void)sess.commit_preview();
        require(!dec.finished() && dec.continuation == text::ContinuationAction::ApplyTargetControl,
                "premature <|im_end|> inside <think> must trigger ApplyTargetControl");
        require(dec.accepted_tokens + 1U == prem.size(),
                "premature <|im_end|> itself must not be accepted");
        auto ctrl = sess.pending_control_tokens();
        require(!ctrl.empty(), "pending thinking control tokens must be non-empty");
        auto dctrl = sess.preview_control(ctrl, 256);
        (void)sess.commit_preview();
        require(!dctrl.finished(), "control close must keep generation open for answer");
        auto ans = fe.tokenize_text("Final answer.<|im_end|>");
        std::string content;
        auto dans = sess.preview_model(ans, 200, FinishReason::OutputLimit);
        for (const auto& delta : sess.commit_preview()) {
            if (delta.channel == OutputChannel::Content) content += delta.text;
        }
        require(dans.finish_reason == FinishReason::StopToken && content == "Final answer.",
                "answer after premature-EOS recovery must succeed cleanly");
    }
    // 7. reasoning_effort aliases medium/max/minimal in chat_template_kwargs must normalize without 400.
    {
        PromptInput pi;
        pi.messages.push_back(ChatMessage{.role = ChatRole::User, .content = "hi"});
        pi.options.chat_template_kwargs_json = R"({"reasoning_effort":"medium"})";
        auto p_med = fe.prepare(pi);
        require(p_med.starts_in_reasoning, "medium reasoning_effort should normalize to high");
    }
    std::cout << "  qwen4 frontend + reasoning + loop-guard + tool-call + recovery ok\n";
}

void test_openai_responses_protocol() {
    using Json = serve::RequestJson;
    const Json req_json = Json::parse(R"({
        "model": "Qwen4-35B-A3B-Uncensored",
        "stream": true,
        "instructions": "Be concise.",
        "reasoning": {"effort": "xhigh", "budget_tokens": 24576},
        "chat_template_kwargs": {"reasoning_effort": "xhigh", "enable_thinking": true, "preserve_thinking": false},
        "temperature": 0.65,
        "top_p": 0.95,
        "extra_params": {"top_k": 20, "min_p": 0.02, "presence_penalty": 0.4},
        "max_output_tokens": 36864,
        "store": false,
        "parallel_tool_calls": false,
        "tools": [
            {
                "type": "function",
                "name": "exec_command",
                "description": "Run shell command",
                "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
                "strict": true
            },
            {"type": "web_search"}
        ],
        "input": [
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "Check files"},
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}
            ]},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "Let me list files."}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Listing now."}]},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "exec_command", "arguments": "{\"cmd\":\"ls\"}"},
            {"type": "function_call_output", "call_id": "call_1", "output": "README.md"}
        ]
    })");

    serve::RequestLimits limits;
    limits.default_max_tokens = 8192;
    auto parsed               = serve::parse_responses_request(req_json, limits);
    require(parsed.model == "Qwen4-35B-A3B-Uncensored", "responses model mismatch");
    require(parsed.stream, "responses stream mismatch");
    require(parsed.generation.max_tokens == 36864, "responses max_output_tokens mismatch");
    require(parsed.generation.reasoning_effort == ReasoningEffort::XHigh, "responses effort mismatch");
    require(parsed.generation.enable_thinking == true, "responses enable_thinking mismatch");
    require(parsed.generation.preserve_thinking == false, "responses preserve_thinking mismatch");
    require(parsed.generation.thinking_budget == 24576U, "responses thinking_budget mismatch");
    require(parsed.generation.sampling.top_k == 20, "responses extra_params top_k mismatch");
    require(parsed.generation.sampling.min_p && std::abs(*parsed.generation.sampling.min_p - 0.02) < 1e-6,
            "responses extra_params min_p mismatch");
    require(parsed.generation.sampling.presence_penalty &&
                std::abs(*parsed.generation.sampling.presence_penalty - 0.4) < 1e-6,
            "responses extra_params presence_penalty mismatch");
    require(parsed.generation.tools.size() == 1 && parsed.generation.tools[0].name == "exec_command",
            "responses flat tool parsing failed");
    // instructions(System) + user + merged assistant(reasoning+text+tool_call) + tool = 4 turns
    require(parsed.generation.messages.size() == 4, "responses message merging count mismatch");
    require(parsed.generation.messages[0].role == ChatRole::System, "turn 0 should be system");
    require(parsed.generation.messages[1].role == ChatRole::User, "turn 1 should be user");
    require(parsed.generation.messages[1].content.size() == 2 &&
                parsed.generation.messages[1].content[0].text == "Check files" &&
                parsed.generation.messages[1].content[1].kind == serve::ContentPartKind::ImageUrl &&
                parsed.generation.messages[1].content[1].media_url == "data:image/png;base64,AAAA",
            "native image part parsing mismatch");
    require(parsed.generation.messages[2].role == ChatRole::Assistant, "turn 2 should be assistant");
    require(parsed.generation.messages[2].reasoning_content == "Let me list files.",
            "merged assistant reasoning mismatch");
    require(parsed.generation.messages[2].content.size() == 1 &&
                parsed.generation.messages[2].content[0].text == "Listing now.",
            "merged assistant content mismatch");
    require(parsed.generation.messages[2].tool_calls.size() == 1 &&
                parsed.generation.messages[2].tool_calls[0].id == "call_1",
            "merged assistant tool_call mismatch");
    require(parsed.generation.messages[3].role == ChatRole::Tool &&
                parsed.generation.messages[3].tool_call_id == "call_1",
            "turn 3 should be tool");

    // Verify non-streaming and streaming response encoding.
    serve::GenerationOutcome outcome;
    outcome.prompt_tokens                    = 100;
    outcome.completion_tokens                = 25;
    outcome.reasoning_tokens                 = 10;
    outcome.metrics.reused_prompt_tokens     = 50;
    outcome.reasoning                        = "Checking output.";
    outcome.text                             = "Found README.md.";
    outcome.finish_reason                    = FinishReason::StopToken;
    outcome.tool_calls.push_back(GeneratedToolCall{"exec_command", R"({"cmd":"pwd"})"});

    auto identity = serve::make_openai_responses_identity(parsed.model);
    auto sync_str = serve::make_responses_response(identity, outcome);
    auto sync_obj = nlohmann::json::parse(sync_str);
    require(sync_obj["object"] == "response" && sync_obj["status"] == "completed",
            "sync response envelope mismatch");
    require(sync_obj["output"].size() == 3, "sync response output items mismatch");
    require(sync_obj["output"][0]["type"] == "reasoning", "sync output 0 should be reasoning");
    require(sync_obj["output"][1]["type"] == "message", "sync output 1 should be message");
    require(sync_obj["output"][2]["type"] == "function_call" &&
                sync_obj["output"][2]["name"] == "exec_command",
            "sync output 2 should be function_call");
    require(sync_obj["usage"]["input_tokens"] == 100 &&
                sync_obj["usage"]["input_tokens_details"]["cached_tokens"] == 50,
            "sync usage mismatch");

    serve::OpenAIResponsesStream stream(identity);
    std::string sse;
    for (const auto& ev : stream.start()) { sse += ev; }
    for (const auto& ev : stream.reasoning_delta("Checking ")) { sse += ev; }
    for (const auto& ev : stream.reasoning_delta("output.")) { sse += ev; }
    for (const auto& ev : stream.content_delta("Found README.md.")) { sse += ev; }
    for (const auto& ev : stream.finish(outcome)) { sse += ev; }
    require(sse.find("event: response.created\n") != std::string::npos, "missing response.created");
    require(sse.find("event: response.reasoning_text.delta\n") != std::string::npos,
            "missing reasoning delta");
    require(sse.find("event: response.output_text.delta\n") != std::string::npos,
            "missing output_text delta");
    require(sse.find("event: response.function_call_arguments.done\n") != std::string::npos,
            "missing function_call_arguments.done");
    require(sse.find("event: response.completed\n") != std::string::npos,
            "missing response.completed");
    std::cout << "  openai_responses protocol ok\n";
}

}  // namespace

int main(int argc, char** argv) {
    static const std::vector<qa01::Subcase> kSubcases = {
        {"reasoning_cli", qa01::Phase::kPreLive,
         "reasoning-effort parsing + CLI EngineOptions flag parsing"},
        {"speculation_controller", qa01::Phase::kPreLive,
         "speculation width/source/adaptation/probe controller behaviour"},
        {"responses_protocol", qa01::Phase::kPreLive,
         "OpenAI responses request parsing + sync/stream response encoding"},
        {"frontend", qa01::Phase::kFinalLive,
         "Qwen4 frontend/chat-template/output-session vs tokenizer fixture "
         "(QWENGINE_TOKENIZER_DIR; model-repo fixture, FINAL_LIVE: explicit --subcase + "
         "QWENGINE_ALLOW_FINAL_LIVE=1 + QWENGINE_TOKENIZER_DIR)"},
    };
    const std::string sel = qa01::select_subcase(argc, argv, kSubcases);
    // QA01-R01A (review finding R01): default dispatch is structurally
    // PRE_LIVE-only. FINAL_LIVE subcases are reachable ONLY through explicit
    // --subcase selection; default dispatch never calls gate_final_live and
    // never reads the artifact env var, so a contaminated environment cannot
    // cause a PRE_LIVE invocation to reach a real artifact loader.
    const bool default_dispatch = sel.empty();
    const auto want     = [&](const char* n) { return sel == n; };
    const auto want_pre = [&](const char* n) { return default_dispatch || sel == n; };

    std::cout << "[test_text_and_spec]\n";
    qa01::OutcomeLedger ledger;
    if (default_dispatch) qa01::note_structural_deferrals(kSubcases, &ledger);

    try {
        // Gate the FINAL_LIVE subcase host-only, before any test work.
        if (want("frontend")) {
            const qa01::GateResult g =
                qa01::gate_final_live("frontend", "QWENGINE_TOKENIZER_DIR");
            if (g.decision == qa01::GateDecision::kExecute) {
                // DORMANT since QA01-R01C-A: the gate returns kClosed for
                // allow+path (env-only authorization is not authorization);
                // real execution stays CLOSED until the freeze authorization
                // contract (C-07 / C-B). Unreachable until then; documented
                // re-wiring point.
                qa01::note_boundary("frontend", "QWENGINE_TOKENIZER_DIR", g.path);
                test_qwen4_frontend(g.path);
                ledger.record("frontend", qa01::Outcome::kExecuted);
            } else if (g.decision == qa01::GateDecision::kRefused ||
                       g.decision == qa01::GateDecision::kClosed) {
                // kClosed: the gate printed the QA01-FINAL-CLOSED diagnostic
                // (C-10a) — no tokenizer fixture opened, never PASS.
                ledger.record("frontend", qa01::Outcome::kFailed);
            } else {
                ledger.record("frontend",
                              g.decision == qa01::GateDecision::kDeferredLive
                                  ? qa01::Outcome::kDeferredLive
                                  : qa01::Outcome::kBlocked);
            }
            return ledger.finish("test_text_and_spec");
        }

        if (want_pre("reasoning_cli")) {
            test_reasoning_effort_and_cli();
            ledger.record("reasoning_cli", qa01::Outcome::kExecuted);
        }
        if (want_pre("speculation_controller")) {
            test_speculation_controller();
            ledger.record("speculation_controller", qa01::Outcome::kExecuted);
        }
        if (want_pre("responses_protocol")) {
            test_openai_responses_protocol();
            ledger.record("responses_protocol", qa01::Outcome::kExecuted);
        }
        return ledger.finish("test_text_and_spec");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL test_text_and_spec: %s\n", e.what());
        return 1;
    }
}

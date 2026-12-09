// Native OpenAI Responses API (/v1/responses) protocol adapter for qwengine-ada.
#pragma once

#include "serve/generation_service.h"
#include "serve/request.h"
#include "serve/request_json.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace qwengine::serve {

struct OpenAIResponsesRequest {
    std::string model;
    bool stream = false;
    GenerationRequest generation;
};

struct OpenAIResponsesIdentity {
    std::string id;
    std::string model;
    std::int64_t created_at = 0;
};

OpenAIResponsesRequest parse_responses_request(const RequestJson& body,
                                               const RequestLimits& limits);

OpenAIResponsesIdentity make_openai_responses_identity(std::string model);

std::string make_responses_response(const OpenAIResponsesIdentity& identity,
                                    const GenerationOutcome& outcome);

class OpenAIResponsesStream {
public:
    explicit OpenAIResponsesStream(OpenAIResponsesIdentity identity);

    std::vector<std::string> start();
    std::vector<std::string> reasoning_delta(const std::string& text);
    std::vector<std::string> content_delta(const std::string& text);
    std::vector<std::string> finish(const GenerationOutcome& outcome);

private:
    std::string emit(const char* event_name, nlohmann::json payload);
    void ensure_reasoning_open(std::vector<std::string>& out);
    void close_reasoning_if_open(std::vector<std::string>& out, const std::string& final_text);
    void ensure_message_open(std::vector<std::string>& out);
    void close_message_if_open(std::vector<std::string>& out, const std::string& final_text);

    OpenAIResponsesIdentity identity_;
    int sequence_number_   = 0;
    int next_output_index_ = 0;
    bool started_          = false;
    bool finished_         = false;

    std::string reasoning_item_id_;
    int reasoning_output_index_ = -1;
    bool reasoning_open_        = false;
    bool reasoning_closed_      = false;
    std::string reasoning_accumulated_;

    std::string message_item_id_;
    int message_output_index_ = -1;
    bool message_open_        = false;
    bool message_closed_      = false;
    std::string message_accumulated_;
};

} // namespace qwengine::serve

#include "server-ipc-events.h"

#include <utility>

bool server_ipc_sse_accumulator::feed(
        const std::string & bytes,
        std::vector<json> & events,
        std::string & error) {
    for (const char ch : bytes) {
        if (ch == '\n') {
            std::string line = std::move(line_buffer);
            line_buffer.clear();
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            if (!process_line(line, events, error)) {
                return false;
            }
        } else {
            line_buffer.push_back(ch);
        }
    }
    return true;
}

bool server_ipc_sse_accumulator::finish(
        std::vector<json> & events,
        std::string & error) {
    if (!line_buffer.empty()) {
        std::string line = std::move(line_buffer);
        line_buffer.clear();
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (!process_line(line, events, error)) {
            return false;
        }
    }
    if (!data_lines.empty() && !process_data(events, error)) {
        return false;
    }
    return true;
}

bool server_ipc_sse_accumulator::process_line(
        const std::string & line,
        std::vector<json> & events,
        std::string & error) {
    if (line.empty()) {
        return process_data(events, error);
    }
    if (line[0] == ':') {
        return true;
    }
    if (line.compare(0, 5, "data:") == 0) {
        size_t start = 5;
        if (start < line.size() && line[start] == ' ') {
            ++start;
        }
        data_lines.push_back(line.substr(start));
    }
    return true;
}

bool server_ipc_sse_accumulator::process_data(
        std::vector<json> & events,
        std::string & error) {
    if (data_lines.empty()) {
        return true;
    }
    std::string data;
    for (size_t i = 0; i < data_lines.size(); ++i) {
        if (i != 0) {
            data.push_back('\n');
        }
        data += data_lines[i];
    }
    data_lines.clear();

    if (data == "[DONE]") {
        return true;
    }

    const json chunk = json::parse_no_throw(data);
    if (chunk.is_discarded() || !chunk.is_object()) {
        error = "Worker chat stream contained an invalid SSE JSON data frame.";
        return false;
    }
    if (chunk.contains("usage") && chunk["usage"].is_object()) {
        json usage_event = {
            {"type", "round_usage"},
            {"usage", chunk["usage"]},
        };
        if (chunk.contains("timings") && chunk["timings"].is_object()) {
            usage_event["timings"] = chunk["timings"];
        }
        events.push_back(std::move(usage_event));
    }

    if (!chunk.contains("choices") || !chunk["choices"].is_array()) {
        return true; // usage-only terminal frames have no choices
    }

    for (const auto & choice : chunk["choices"]) {
        if (!choice.is_object()) {
            continue;
        }
        if (choice.contains("delta") && choice["delta"].is_object()) {
            const json & delta = choice["delta"];
            for (const char * key : {"reasoning_content", "reasoning", "thinking"}) {
                if (delta.contains(key) && delta[key].is_string() && !delta[key].get<std::string>().empty()) {
                    events.push_back({{"type", "reasoning_delta"}, {"text", delta[key]}});
                    break;
                }
            }
            if (delta.contains("content") && delta["content"].is_string()
                    && !delta["content"].get<std::string>().empty()) {
                events.push_back({{"type", "text_delta"}, {"text", delta["content"]}});
            }
            if (delta.contains("tool_calls") && delta["tool_calls"].is_array()) {
                for (const auto & partial : delta["tool_calls"]) {
                    if (!partial.is_object() || !partial.contains("index") || !partial["index"].is_number_integer()) {
                        error = "Worker chat stream contained a Tool-call delta without an integer index.";
                        return false;
                    }
                    const int index = partial["index"].get<int>();
                    json & call = tool_calls[index];
                    if (!call.is_object()) {
                        call = {{"id", ""}, {"type", "function"}, {"function", {{"name", ""}, {"arguments", ""}}}};
                    }
                    if (partial.contains("id") && partial["id"].is_string()) {
                        call["id"] = partial["id"];
                    }
                    if (partial.contains("type") && partial["type"].is_string()) {
                        call["type"] = partial["type"];
                    }
                    if (partial.contains("function") && partial["function"].is_object()) {
                        const json & function = partial["function"];
                        if (function.contains("name") && function["name"].is_string()) {
                            call["function"]["name"] = call["function"]["name"].get<std::string>()
                                + function["name"].get<std::string>();
                        }
                        if (function.contains("arguments") && function["arguments"].is_string()) {
                            call["function"]["arguments"] = call["function"]["arguments"].get<std::string>()
                                + function["arguments"].get<std::string>();
                        }
                    }
                }
            }
        }
        if (choice.contains("finish_reason") && !choice["finish_reason"].is_null()) {
            if (!finish_tool_calls(events, error)) {
                return false;
            }
            events.push_back({
                {"type", "round_complete"},
                {"finish_reason", choice["finish_reason"]},
            });
        }
    }
    return true;
}

bool server_ipc_sse_accumulator::finish_tool_calls(
        std::vector<json> & events,
        std::string & error) {
    if (tool_calls.empty()) {
        return true;
    }
    json complete_calls = json::array();
    for (const auto & entry : tool_calls) {
        const json & partial = entry.second;
        if (!partial.contains("id") || !partial["id"].is_string() || partial["id"].get<std::string>().empty()
                || !partial.contains("function") || !partial["function"].is_object()
                || !partial["function"].contains("name") || !partial["function"]["name"].is_string()
                || partial["function"]["name"].get<std::string>().empty()) {
            error = "Worker chat stream ended with an incomplete Tool-call identity or function name.";
            return false;
        }
        const std::string arguments = partial["function"].value("arguments", std::string("{}"));
        json parsed_arguments = json::parse_no_throw(arguments);
        if (parsed_arguments.is_discarded() || !parsed_arguments.is_object()) {
            error = "Worker chat stream contained invalid JSON Tool-call arguments: [" + arguments + "]";
            return false;
        }
        complete_calls.push_back({
            {"id", partial["id"]},
            {"type", partial.value("type", std::string("function"))},
            {"function", {{"name", partial["function"]["name"]}, {"arguments", parsed_arguments}}},
        });
    }
    events.push_back({{"type", "tool_calls"}, {"tool_calls", std::move(complete_calls)}});
    tool_calls.clear();
    return true;
}

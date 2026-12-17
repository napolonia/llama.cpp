#pragma once

#include "server-common.h"

#include <map>
#include <string>
#include <vector>

// Reassembles OpenAI-compatible SSE chat-completion chunks into ordered
// Worker turn events. Tool calls are emitted only after the response round
// has supplied their complete IDs, names, and JSON arguments.
class server_ipc_sse_accumulator {
public:
    bool feed(const std::string & bytes, std::vector<json> & events, std::string & error);
    bool finish(std::vector<json> & events, std::string & error);

private:
    bool process_line(const std::string & line, std::vector<json> & events, std::string & error);
    bool process_data(std::vector<json> & events, std::string & error);
    bool finish_tool_calls(std::vector<json> & events, std::string & error);

    std::string line_buffer;
    std::vector<std::string> data_lines;
    std::map<int, json> tool_calls;
    bool saw_done = false;
};

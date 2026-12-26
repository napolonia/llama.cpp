#include "server-ipc.h"

#include "server-context.h"
#include "server-http.h"
#include "server-ipc-events.h"
#include "server-common.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>
#include <utility>

#ifndef _WIN32
#include <cerrno>
#include <poll.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace {
constexpr uint32_t IPC_PROTOCOL_VERSION = 1;
constexpr uint32_t IPC_MAX_FRAME_BYTES = 32 * 1024 * 1024;

json ipc_error(const std::string & code, const std::string & message) {
    return {
        {"version", IPC_PROTOCOL_VERSION},
        {"ok", false},
        {"error", {{"code", code}, {"message", message}}},
    };
}

bool valid_request_id(const json & value) {
    return value.is_number_integer() && value.get<long long>() > 0;
}

bool valid_nonnegative_integer(const json & value) {
    return value.is_number_integer() && value.get<int64_t>() >= 0;
}

bool valid_nonempty_string(const json & value) {
    return value.is_string() && !value.get<std::string>().empty();
}

bool valid_error_envelope(const json & value) {
    return value.is_object()
        && value.contains("code") && valid_nonempty_string(value["code"])
        && value.contains("message") && valid_nonempty_string(value["message"]);
}


}

server_ipc_context::server_ipc_context(int fd_, int cancel_fd_, server_routes & routes_, server_context & ctx_server_)
    : fd(fd_), cancel_fd(cancel_fd_), routes(routes_), ctx_server(ctx_server_) {
}

server_ipc_context::~server_ipc_context() {
    stop();
    join();
}

bool server_ipc_context::begin_turn(
        const std::string & turn_id,
        uint64_t request_id,
        std::string & error) {
    if (turn_id.empty() || request_id == 0) {
        error = "A logical turn requires a non-empty turn ID and a non-zero IPC request ID.";
        return false;
    }
    std::lock_guard<std::mutex> lock(turn_mutex);
    if (pending_turns.count(turn_id) != 0) {
        error = "The logical turn ID is already active.";
        return false;
    }
    pending_turn pending;
    pending.request_id = request_id;
    pending_turns.emplace(turn_id, std::move(pending));
    return true;
}

bool server_ipc_context::register_tool_calls(
        const std::string & turn_id,
        const std::vector<std::string> & tool_call_ids,
        std::string & error) {
    if (tool_call_ids.empty()) {
        error = "At least one Tool call ID is required.";
        return false;
    }
    std::unordered_set<std::string> unique_ids;
    for (const auto & id : tool_call_ids) {
        if (id.empty() || !unique_ids.insert(id).second) {
            error = "Tool call IDs must be non-empty and unique within a registration batch.";
            return false;
        }
    }

    std::lock_guard<std::mutex> lock(turn_mutex);
    const auto turn = pending_turns.find(turn_id);
    if (turn == pending_turns.end()) {
        error = "The logical turn is not active.";
        return false;
    }
    for (const auto & id : tool_call_ids) {
        if (turn->second.tool_results.count(id) != 0) {
            error = "A Tool call ID is already registered for this logical turn.";
            return false;
        }
    }
    for (const auto & id : tool_call_ids) {
        turn->second.tool_results.emplace(id, std::nullopt);
    }
    return true;
}

bool server_ipc_context::wait_for_tool_results(
        const std::string & turn_id,
        const std::vector<std::string> & tool_call_ids,
        std::vector<json> & results,
        std::string & error) {
    if (tool_call_ids.empty()) {
        error = "At least one Tool call ID is required when waiting for results.";
        return false;
    }
    std::unordered_set<std::string> unique_ids;
    for (const auto & id : tool_call_ids) {
        if (id.empty() || !unique_ids.insert(id).second) {
            error = "Tool call IDs to await must be non-empty and unique.";
            return false;
        }
    }

    std::unique_lock<std::mutex> lock(turn_mutex);
    const auto turn = pending_turns.find(turn_id);
    if (turn == pending_turns.end()) {
        error = "The logical turn is not active.";
        return false;
    }
    for (const auto & id : tool_call_ids) {
        if (turn->second.tool_results.count(id) == 0) {
            error = "A requested Tool call ID is not registered for this logical turn.";
            return false;
        }
    }

    const uint64_t request_id = turn->second.request_id;
    turn_condition.wait(lock, [this, &turn_id, &tool_call_ids, request_id]() {
        if (stopping.load()) {
            return true;
        }
        {
            std::lock_guard<std::mutex> cancellation_lock(cancellation_mutex);
            if (cancelled_request_ids.count(request_id) != 0) {
                return true;
            }
        }
        const auto active_turn = pending_turns.find(turn_id);
        if (active_turn == pending_turns.end()) {
            return true;
        }
        for (const auto & id : tool_call_ids) {
            const auto result = active_turn->second.tool_results.find(id);
            if (result == active_turn->second.tool_results.end() || !result->second.has_value()) {
                return false;
            }
        }
        return true;
    });

    if (stopping.load()) {
        error = "Worker shutdown interrupted the pending Tool-result wait.";
        return false;
    }
    {
        std::lock_guard<std::mutex> cancellation_lock(cancellation_mutex);
        if (cancelled_request_ids.count(request_id) != 0) {
            error = "Logical turn was cancelled while waiting for Tool results.";
            return false;
        }
    }
    const auto active_turn = pending_turns.find(turn_id);
    if (active_turn == pending_turns.end()) {
        error = "The logical turn ended while waiting for Tool results.";
        return false;
    }

    results.clear();
    results.reserve(tool_call_ids.size());
    for (const auto & id : tool_call_ids) {
        const auto result = active_turn->second.tool_results.find(id);
        if (result == active_turn->second.tool_results.end() || !result->second.has_value()) {
            error = "A Tool result disappeared before the batch was collected.";
            return false;
        }
        results.push_back(*result->second);
    }
    return true;
}

void server_ipc_context::end_turn(const std::string & turn_id) {
    {
        std::lock_guard<std::mutex> lock(turn_mutex);
        pending_turns.erase(turn_id);
    }
    {
        std::lock_guard<std::mutex> lock(context_mutex);
        for (auto request = pending_context_operations.begin(); request != pending_context_operations.end();) {
            auto & stages = request->second;
            for (auto stage = stages.begin(); stage != stages.end();) {
                if (stage->second.turn_id == turn_id) {
                    stage = stages.erase(stage);
                } else {
                    ++stage;
                }
            }
            if (stages.empty()) {
                request = pending_context_operations.erase(request);
            } else {
                ++request;
            }
        }
    }
    turn_condition.notify_all();
    context_condition.notify_all();
}

bool server_ipc_context::begin_context_operation(
        uint64_t request_id,
        const std::string & turn_id,
        const std::string & stage_id,
        uint64_t stage_sequence,
        uint64_t candidate_revision,
        context_gate gate,
        std::string & error) {
    if (request_id == 0 || turn_id.empty() || stage_id.empty() || stage_sequence == 0
            || (gate == context_gate::prepare && candidate_revision != 0)) {
        error = "A Context operation requires valid request, turn, stage, sequence, and initial candidate revision identities.";
        SRV_DBG("CONTEXT_TRACE phase=operation_rejected request=%llu turn=%s stage=%s sequence=%llu revision=%llu reason=invalid_identity error=%s\n",
                static_cast<unsigned long long>(request_id), turn_id.c_str(), stage_id.c_str(),
                static_cast<unsigned long long>(stage_sequence),
                static_cast<unsigned long long>(candidate_revision), error.c_str());
        return false;
    }
    std::lock_guard<std::mutex> context_lock(context_mutex);
    {
        std::lock_guard<std::mutex> cancellation_lock(cancellation_mutex);
        if (stopping.load() || active_request_ids.count(request_id) == 0) {
            error = "The originating model-turn request is no longer active.";
            SRV_DBG("CONTEXT_TRACE phase=operation_rejected request=%llu turn=%s stage=%s sequence=%llu revision=%llu reason=request_not_active stopping=%d\n",
                    static_cast<unsigned long long>(request_id), turn_id.c_str(), stage_id.c_str(),
                    static_cast<unsigned long long>(stage_sequence),
                    static_cast<unsigned long long>(candidate_revision), stopping.load() ? 1 : 0);
            return false;
        }
        if (cancelled_request_ids.count(request_id) != 0) {
            error = "The originating model-turn request was cancelled.";
            SRV_DBG("CONTEXT_TRACE phase=operation_rejected request=%llu turn=%s stage=%s sequence=%llu revision=%llu reason=request_cancelled\n",
                    static_cast<unsigned long long>(request_id), turn_id.c_str(), stage_id.c_str(),
                    static_cast<unsigned long long>(stage_sequence),
                    static_cast<unsigned long long>(candidate_revision));
            return false;
        }
    }
    {
        std::lock_guard<std::mutex> turn_lock(turn_mutex);
        const auto active_turn = pending_turns.find(turn_id);
        if (active_turn == pending_turns.end() || active_turn->second.request_id != request_id) {
            error = "The Context operation does not match the active logical turn.";
            SRV_DBG("CONTEXT_TRACE phase=operation_rejected request=%llu turn=%s stage=%s sequence=%llu revision=%llu reason=turn_correlation_mismatch\n",
                    static_cast<unsigned long long>(request_id), turn_id.c_str(), stage_id.c_str(),
                    static_cast<unsigned long long>(stage_sequence),
                    static_cast<unsigned long long>(candidate_revision));
            return false;
        }
    }
    const std::string operation_key = stage_id
        + (gate == context_gate::prepare ? "\x1fprepare\x1f" : "\x1fvalidate\x1f")
        + std::to_string(candidate_revision);
    auto & stages = pending_context_operations[request_id];
    if (stages.count(operation_key) != 0) {
        error = "A Context operation already exists for this stage and gate.";
        SRV_DBG("CONTEXT_TRACE phase=operation_rejected request=%llu turn=%s gate=%s stage=%s sequence=%llu revision=%llu reason=duplicate_operation\n",
                static_cast<unsigned long long>(request_id), turn_id.c_str(),
                gate == context_gate::prepare ? "prepare" : "validate", stage_id.c_str(),
                static_cast<unsigned long long>(stage_sequence),
                static_cast<unsigned long long>(candidate_revision));
        return false;
    }
    stages.emplace(operation_key, pending_context_operation{
        request_id, turn_id, stage_id, stage_sequence, candidate_revision, gate, std::nullopt, false
    });
    SRV_DBG("CONTEXT_TRACE phase=operation_begin request=%llu turn=%s gate=%s stage=%s sequence=%llu revision=%llu pending=%zu\n",
            static_cast<unsigned long long>(request_id), turn_id.c_str(),
            gate == context_gate::prepare ? "prepare" : "validate", stage_id.c_str(),
            static_cast<unsigned long long>(stage_sequence),
            static_cast<unsigned long long>(candidate_revision), stages.size());
    return true;
}

bool server_ipc_context::wait_for_context_reply(
        uint64_t request_id,
        const std::string & turn_id,
        const std::string & stage_id,
        uint64_t stage_sequence,
        uint64_t candidate_revision,
        context_gate gate,
        json & reply,
        std::string & error) {
    std::unique_lock<std::mutex> context_lock(context_mutex);
    const auto request = pending_context_operations.find(request_id);
    if (request == pending_context_operations.end()) {
        error = "The Context operation is no longer pending.";
        SRV_DBG("CONTEXT_TRACE phase=reply_wait_rejected request=%llu turn=%s gate=%s stage=%s sequence=%llu revision=%llu reason=request_operation_missing\n",
                static_cast<unsigned long long>(request_id), turn_id.c_str(),
                gate == context_gate::prepare ? "prepare" : "validate", stage_id.c_str(),
                static_cast<unsigned long long>(stage_sequence),
                static_cast<unsigned long long>(candidate_revision));
        return false;
    }
    const std::string operation_key = stage_id
        + (gate == context_gate::prepare ? "\x1fprepare\x1f" : "\x1fvalidate\x1f")
        + std::to_string(candidate_revision);
    const auto operation = request->second.find(operation_key);
    if (operation == request->second.end()) {
        error = "The Context operation is no longer pending.";
        SRV_DBG("CONTEXT_TRACE phase=reply_wait_rejected request=%llu turn=%s gate=%s stage=%s sequence=%llu revision=%llu reason=stage_operation_missing\n",
                static_cast<unsigned long long>(request_id), turn_id.c_str(),
                gate == context_gate::prepare ? "prepare" : "validate", stage_id.c_str(),
                static_cast<unsigned long long>(stage_sequence),
                static_cast<unsigned long long>(candidate_revision));
        return false;
    }
    const auto & initial = operation->second;
    if (initial.turn_id != turn_id || initial.stage_sequence != stage_sequence
            || initial.candidate_revision != candidate_revision) {
        error = "The Context wait correlation does not match its registered operation.";
        SRV_DBG("CONTEXT_TRACE phase=reply_wait_rejected request=%llu turn=%s gate=%s stage=%s sequence=%llu revision=%llu reason=correlation_mismatch\n",
                static_cast<unsigned long long>(request_id), turn_id.c_str(),
                gate == context_gate::prepare ? "prepare" : "validate", stage_id.c_str(),
                static_cast<unsigned long long>(stage_sequence),
                static_cast<unsigned long long>(candidate_revision));
        return false;
    }

    SRV_DBG("CONTEXT_TRACE phase=reply_wait_begin request=%llu turn=%s gate=%s stage=%s sequence=%llu revision=%llu\n",
            static_cast<unsigned long long>(request_id), turn_id.c_str(),
            gate == context_gate::prepare ? "prepare" : "validate", stage_id.c_str(),
            static_cast<unsigned long long>(stage_sequence),
            static_cast<unsigned long long>(candidate_revision));
    context_condition.wait(context_lock, [this, request_id, &operation_key]() {
        if (stopping.load() || peer_closed()) {
            return true;
        }
        {
            std::lock_guard<std::mutex> cancellation_lock(cancellation_mutex);
            if (cancelled_request_ids.count(request_id) != 0
                    || active_request_ids.count(request_id) == 0) {
                return true;
            }
        }
        const auto active_request = pending_context_operations.find(request_id);
        if (active_request == pending_context_operations.end()) {
            return true;
        }
        const auto active_stage = active_request->second.find(operation_key);
        return active_stage == active_request->second.end() || active_stage->second.reply.has_value();
    });

    if (stopping.load() || peer_closed()) {
        error = "Worker shutdown or IPC peer disconnect interrupted the Context wait.";
    } else {
        std::lock_guard<std::mutex> cancellation_lock(cancellation_mutex);
        if (cancelled_request_ids.count(request_id) != 0) {
            error = "The originating model-turn request was cancelled.";
        } else if (active_request_ids.count(request_id) == 0) {
            error = "The originating model-turn request is no longer active.";
        }
    }
    if (!error.empty()) {
        SRV_DBG("CONTEXT_TRACE phase=reply_wait_end request=%llu turn=%s gate=%s stage=%s sequence=%llu revision=%llu result=error error=%s\n",
                static_cast<unsigned long long>(request_id), turn_id.c_str(),
                gate == context_gate::prepare ? "prepare" : "validate", stage_id.c_str(),
                static_cast<unsigned long long>(stage_sequence),
                static_cast<unsigned long long>(candidate_revision), error.c_str());
        const auto active_request = pending_context_operations.find(request_id);
        if (active_request != pending_context_operations.end()) {
            active_request->second.erase(operation_key);
            if (active_request->second.empty()) pending_context_operations.erase(active_request);
        }
        return false;
    }

    const auto active_request = pending_context_operations.find(request_id);
    if (active_request == pending_context_operations.end()) {
        error = "The Context operation ended before its reply was collected.";
        return false;
    }
    const auto active_stage = active_request->second.find(operation_key);
    if (active_stage == active_request->second.end() || !active_stage->second.reply.has_value()) {
        error = "The Context operation ended without a reply.";
        return false;
    }
    if (active_stage->second.consumed) {
        error = "The Context reply was already consumed.";
        return false;
    }
    reply = *active_stage->second.reply;
    active_stage->second.consumed = true;
    const std::string reply_outcome = gate == context_gate::prepare
        ? reply.value("outcome", std::string("missing"))
        : reply.value("decision", std::string("missing"));
    SRV_DBG("CONTEXT_TRACE phase=reply_wait_end request=%llu turn=%s gate=%s stage=%s sequence=%llu revision=%llu result=received outcome=%s\n",
            static_cast<unsigned long long>(request_id), turn_id.c_str(),
            gate == context_gate::prepare ? "prepare" : "validate", stage_id.c_str(),
            static_cast<unsigned long long>(stage_sequence),
            static_cast<unsigned long long>(candidate_revision), reply_outcome.c_str());
    return true;
}

bool server_ipc_context::start() {
#ifdef _WIN32
    SRV_ERR("%s", "betterVRAMd inherited-descriptor IPC is only supported on POSIX platforms\n");
    return false;
#else
    if (fd < 0 || cancel_fd < 0 || started) {
        return false;
    }

    sockaddr_storage address = {};
    socklen_t address_len = sizeof(address);
    int socket_type = 0;
    socklen_t socket_type_len = sizeof(socket_type);
    if (getsockname(fd, reinterpret_cast<sockaddr *>(&address), &address_len) != 0
            || address.ss_family != AF_UNIX
            || getsockopt(fd, SOL_SOCKET, SO_TYPE, &socket_type, &socket_type_len) != 0
            || socket_type != SOCK_STREAM) {
        SRV_ERR("%s", "betterVRAMd control descriptor is not a connected AF_UNIX stream socket\n");
        return false;
    }

    sockaddr_storage cancel_address = {};
    socklen_t cancel_address_len = sizeof(cancel_address);
    int cancel_socket_type = 0;
    socklen_t cancel_socket_type_len = sizeof(cancel_socket_type);
    if (getsockname(cancel_fd, reinterpret_cast<sockaddr *>(&cancel_address), &cancel_address_len) != 0
            || cancel_address.ss_family != AF_UNIX
            || getsockopt(cancel_fd, SOL_SOCKET, SO_TYPE, &cancel_socket_type, &cancel_socket_type_len) != 0
            || cancel_socket_type != SOCK_STREAM) {
        SRV_ERR("%s", "betterVRAMd cancellation descriptor is not a connected AF_UNIX stream socket\n");
        return false;
    }

    try {
        control_thread = std::thread([this]() { run_control(); });
        thread = std::thread([this]() { run(); });
    } catch (const std::exception & e) {
        stopping.store(true);
        if (cancel_fd >= 0) { shutdown(cancel_fd, SHUT_RDWR); }
        if (control_thread.joinable()) { control_thread.join(); }
        SRV_ERR("failed to start betterVRAMd IPC thread: %s\n", e.what());
        return false;
    }
    started = true;

    SRV_INF("%s", "betterVRAMd private worker IPC dispatcher started\n");
    return true;
#endif
}

bool server_ipc_context::announce_ready() {
#ifdef _WIN32
    return false;
#else
    if (!started || stopping.load() || ready_announced.load()) {
        return false;
    }
    // start_loop() is already running when this method is called. Mark the
    // channel active before writing so an immediate peer close still wakes
    // the queue loop rather than leaving it running without a controller.
    ready_announced.store(true);
    if (!write_frame({
            {"version", IPC_PROTOCOL_VERSION},
            {"type", "ready"},
            {"status", "awake"},
        })) {
        ready_announced.store(false);
        SRV_ERR("%s", "failed to send betterVRAMd worker-ready event\n");
        return false;
    }
    SRV_INF("%s", "betterVRAMd private worker IPC is ready\n");
    return true;
#endif
}

void server_ipc_context::stop() {
    stopping.store(true);
    turn_condition.notify_all();
    context_condition.notify_all();
#ifndef _WIN32
    if (fd >= 0) {
        shutdown(fd, SHUT_RDWR);
    }
    if (cancel_fd >= 0) {
        shutdown(cancel_fd, SHUT_RDWR);
    }
#endif
}

void server_ipc_context::join() {
    if (thread.joinable()) {
        thread.join();
    }
    if (control_thread.joinable()) {
        control_thread.join();
    }
#ifndef _WIN32
    if (fd >= 0) {
        close(fd);
        fd = -1;
    }
    if (cancel_fd >= 0) {
        close(cancel_fd);
        cancel_fd = -1;
    }
#endif
}

bool server_ipc_context::read_exact(void * data, size_t size) {
#ifdef _WIN32
    GGML_UNUSED(data);
    GGML_UNUSED(size);
    return false;
#else
    auto * output = static_cast<uint8_t *>(data);
    size_t offset = 0;
    while (offset < size) {
        const ssize_t count = recv(fd, output + offset, size - offset, 0);
        if (count == 0) {
            return false;
        }
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        offset += static_cast<size_t>(count);
    }
    return true;
#endif
}

bool server_ipc_context::write_exact(const void * data, size_t size) {
#ifdef _WIN32
    GGML_UNUSED(data);
    GGML_UNUSED(size);
    return false;
#else
    const auto * input = static_cast<const uint8_t *>(data);
    size_t offset = 0;
    while (offset < size) {
        const ssize_t count = send(fd, input + offset, size - offset, MSG_NOSIGNAL);
        if (count == 0) {
            return false;
        }
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            return false;
        }
        offset += static_cast<size_t>(count);
    }
    return true;
#endif
}

bool server_ipc_context::read_frame(json & message) {
    uint8_t header[4];
    if (!read_exact(header, sizeof(header))) {
        return false;
    }

    const uint32_t size =
        (static_cast<uint32_t>(header[0]) << 24) |
        (static_cast<uint32_t>(header[1]) << 16) |
        (static_cast<uint32_t>(header[2]) << 8)  |
        static_cast<uint32_t>(header[3]);
    if (size == 0 || size > IPC_MAX_FRAME_BYTES) {
        SRV_ERR("invalid betterVRAMd IPC frame length: %u\n", size);
        return false;
    }

    std::string body(size, '\0');
    if (!read_exact(body.data(), body.size())) {
        return false;
    }

    message = json::parse_no_throw(body);
    return !message.is_discarded() && message.is_object();
}

bool server_ipc_context::write_frame(const json & message) {
    std::lock_guard<std::mutex> write_lock(write_mutex);
    std::string body;
    try {
        body = message.dump_safe();
    } catch (const std::exception & e) {
        SRV_ERR("failed to serialize betterVRAMd IPC message: %s\n", e.what());
        return false;
    }
    if (body.empty() || body.size() > IPC_MAX_FRAME_BYTES) {
        SRV_ERR("%s", "betterVRAMd IPC response exceeds the maximum frame size\n");
        return false;
    }

    const uint32_t size = static_cast<uint32_t>(body.size());
    const uint8_t header[4] = {
        static_cast<uint8_t>((size >> 24) & 0xff),
        static_cast<uint8_t>((size >> 16) & 0xff),
        static_cast<uint8_t>((size >> 8) & 0xff),
        static_cast<uint8_t>(size & 0xff),
    };
    return write_exact(header, sizeof(header)) && write_exact(body.data(), body.size());
}

bool server_ipc_context::peer_closed() const {
#ifdef _WIN32
    return true;
#else
    pollfd descriptor = {};
    descriptor.fd = fd;
    descriptor.events = POLLIN | POLLHUP | POLLERR;
    const int result = poll(&descriptor, 1, 0);
    return result > 0 && (descriptor.revents & (POLLHUP | POLLERR | POLLNVAL)) != 0;
#endif
}


bool server_ipc_context::dispatch_model_turn(
        const json & request_id,
        const json & payload,
        json & response) {
    if (!payload.contains("turn_id") || !payload["turn_id"].is_string()
            || payload["turn_id"].get<std::string>().empty()
            || !payload.contains("messages") || !payload["messages"].is_array()
            || (payload.contains("tools") && !payload["tools"].is_array())
            || (payload.contains("generation") && !payload["generation"].is_object())) {
        response = ipc_error("invalid_payload",
                "model_turn requires a non-empty turn_id, messages array, optional tools array, and optional generation object.");
        response["id"] = request_id;
        return true;
    }
    const bool has_conversation_id = payload.contains("conversation_id");
    const bool has_context_source = payload.contains("context_source");
    if (has_conversation_id != has_context_source
            || (has_conversation_id
                && (!payload["conversation_id"].is_string()
                    || payload["conversation_id"].get<std::string>().empty()))) {
        response = ipc_error("invalid_payload",
                "Persistent model_turn requests require a non-empty conversation_id and context_source together.");
        response["id"] = request_id;
        return true;
    }
    if (!routes.post_chat_completions) {
        response = ipc_error("command_unavailable", "The native chat-completion route is unavailable.");
        response["id"] = request_id;
        return true;
    }

    const std::string turn_id = payload["turn_id"].get<std::string>();
    const uint64_t active_request_id = request_id.get<uint64_t>();
    const std::string conversation_id = has_conversation_id
        ? payload["conversation_id"].get<std::string>() : std::string();
    const json context_source = has_context_source ? payload["context_source"] : json();
    SRV_DBG("CHAT_TRACE ipc_request=%llu turn=%s stage=llama_ipc_received payload=%s",
            static_cast<unsigned long long>(active_request_id),
            turn_id.c_str(),
            payload.dump().c_str());
    std::string turn_error;
    std::string source_error;
    if (!begin_turn(turn_id, active_request_id, turn_error)) {
        response = ipc_error("turn_registration_failed", turn_error);
        response["id"] = request_id;
        return true;
    }

    struct turn_cleanup {
        server_ipc_context * owner;
        std::string turn_id;
        uint64_t request_id;
        ~turn_cleanup() {
            owner->end_turn(turn_id);
            std::lock_guard<std::mutex> lock(owner->cancellation_mutex);
            owner->cancelled_request_ids.erase(request_id);
        }
    } cleanup{this, turn_id, active_request_id};

    uint64_t sequence = 0;
    auto emit_event = [&](json data) -> bool {
        data["turn_id"] = turn_id;
        data["sequence"] = ++sequence;
        return write_frame({
            {"version", IPC_PROTOCOL_VERSION},
            {"id", request_id},
            {"event", "turn_event"},
            {"data", std::move(data)},
        });
    };

    auto make_error = [&](const std::string & code, const std::string & message,
            const json & details = json::object()) {
        response = ipc_error(code, message);
        if (!details.empty()) {
            response["error"]["details"] = details;
        }
        response["id"] = request_id;
    };

    const std::function<bool()> should_stop = [this, active_request_id]() {
        if (stopping.load() || peer_closed()) {
            return true;
        }
        std::lock_guard<std::mutex> lock(cancellation_mutex);
        return cancelled_request_ids.count(active_request_id) != 0;
    };

    json messages = payload["messages"];
    json context_provenance = payload.value("context_provenance", json::array());
    // Tool outcomes are forwarded as raw turn data. The Context Manager derives
    // any provenance or retention policy from them.
    json active_tool_results = json::array();
    const json tools = payload.value("tools", json::array());
    json generation = payload.value("generation", json::object());
    generation["messages"] = messages;
    generation["tools"] = tools;
    generation["stream"] = true;
    generation["stream_options"] = {{"include_usage", true}};

    bool enforce_max_tokens = generation.contains("max_tokens")
        && generation["max_tokens"].is_number_integer()
        && generation["max_tokens"].get<int64_t>() >= 0;
    int64_t remaining_max_tokens = enforce_max_tokens
        ? generation["max_tokens"].get<int64_t>()
        : -1;
    bool enforce_reasoning_budget = generation.contains("reasoning_budget_tokens")
        && generation["reasoning_budget_tokens"].is_number_integer()
        && generation["reasoning_budget_tokens"].get<int64_t>() >= 0;
    int64_t remaining_reasoning_budget = enforce_reasoning_budget
        ? generation["reasoning_budget_tokens"].get<int64_t>()
        : -1;

    int64_t total_prompt_tokens = 0;
    int64_t total_completion_tokens = 0;
    int64_t total_reasoning_tokens = 0;
    bool has_prompt_usage = false;
    bool has_completion_usage = false;
    bool has_reasoning_usage = false;
    double total_predicted_ms = 0.0;
    bool has_predicted_ms = false;

    auto aggregate_usage = [&]() {
        json usage = json::object();
        if (has_prompt_usage) usage["prompt_tokens"] = total_prompt_tokens;
        if (has_completion_usage) usage["completion_tokens"] = total_completion_tokens;
        if (has_reasoning_usage) usage["reasoning_tokens"] = total_reasoning_tokens;
        if (has_prompt_usage && has_completion_usage) {
            usage["total_tokens"] = total_prompt_tokens + total_completion_tokens;
        }
        return usage;
    };
    auto aggregate_timings = [&]() {
        json timings = json::object();
        if (has_predicted_ms) {
            timings["predicted_ms"] = total_predicted_ms;
            if (has_completion_usage && total_predicted_ms > 0.0) {
                timings["predicted_per_second"] =
                    static_cast<double>(total_completion_tokens) * 1000.0 / total_predicted_ms;
            }
        }
        return timings;
    };

    SRV_DBG("CHAT_TRACE ipc_request=%llu turn=%s stage=llama_generation_input messages=%s tools=%s generation=%s",
            static_cast<unsigned long long>(active_request_id),
            turn_id.c_str(),
            messages.dump().c_str(),
            tools.dump().c_str(),
            generation.dump().c_str());

    uint64_t stage_sequence = 0;
    for (;;) {
        if (should_stop()) {
            make_error("cancelled", "Logical model turn was cancelled.");
            return true;
        }
        ++stage_sequence;
        uint64_t candidate_revision = 0;
        const std::string stage_id = turn_id + ":stage:" + std::to_string(stage_sequence);
        SRV_DBG("CONTEXT_TRACE phase=stage_begin request=%llu turn=%s stage=%s sequence=%llu messages=%zu\n",
                static_cast<unsigned long long>(active_request_id), turn_id.c_str(),
                stage_id.c_str(), static_cast<unsigned long long>(stage_sequence),
                messages.size());
        if (has_context_source) {
            if (!begin_context_operation(
                    active_request_id, turn_id, stage_id, stage_sequence,
                    candidate_revision, context_gate::prepare, source_error)) {
                make_error(should_stop() ? "cancelled" : "context_internal_error", source_error);
                return true;
            }
            json request_config = payload.value("generation", json::object());
            request_config.erase("messages");
            request_config.erase("tools");
            if (!emit_event({
                    {"type", "context_prepare"},
                    {"stage_id", stage_id},
                    {"stage_sequence", stage_sequence},
                    {"candidate_revision", candidate_revision},
                    {"conversation_id", conversation_id},
                    {"source_manifest", context_source},
                    {"messages", messages},
                    {"provenance", context_provenance},
                    {"active_tool_results", active_tool_results},
                    {"request_config", {
                        {"tools", tools},
                        {"generation", std::move(request_config)},
                    }},
                })) {
                return false;
            }
            json prepared;
            if (!wait_for_context_reply(
                    active_request_id, turn_id, stage_id, stage_sequence,
                    candidate_revision, context_gate::prepare, prepared, source_error)) {
                if (stopping.load()) {
                    make_error("worker_stopping", source_error);
                } else if (should_stop()) {
                    make_error("cancelled", source_error);
                } else {
                    make_error("context_internal_error", source_error);
                }
                return true;
            }
            if (prepared.value("outcome", std::string()) == "fail") {
                const json error = prepared.value("error", json::object());
                make_error(
                    error.value("code", std::string("context_internal_error")),
                    error.value("message", std::string("Context preparation failed.")));
                return true;
            }
            if (prepared.value("outcome", std::string()) != "ready"
                    || !prepared.contains("messages") || !prepared["messages"].is_array()) {
                make_error("context_internal_error",
                    "Context preparation did not return a ready outcome with a messages array.");
                return true;
            }
            messages = prepared["messages"];
            context_provenance = prepared.value("provenance", json::array());
            generation["messages"] = messages;
            SRV_DBG("CONTEXT_TRACE phase=prepare_applied request=%llu turn=%s stage=%s sequence=%llu revision=%llu messages=%zu\n",
                    static_cast<unsigned long long>(active_request_id), turn_id.c_str(),
                    stage_id.c_str(), static_cast<unsigned long long>(stage_sequence),
                    static_cast<unsigned long long>(candidate_revision), messages.size());
        }
        if (!emit_event({{"type", "status"}, {"status", "inference"}})) {
            return false;
        }

        SRV_DBG("CHAT_TRACE ipc_request=%llu turn=%s stage=llama_http_request body=%s",
                static_cast<unsigned long long>(active_request_id),
                turn_id.c_str(),
                generation.dump().c_str());
        // Keep the request object alive through response streaming: response
        // generators retain its address until on_complete().
        server_http_req http_request{
            {}, {}, "/v1/chat/completions", "", generation.dump(), {},
            should_stop, active_request_id, {},
        };
        server_http_res_ptr http_response;
        for (;;) {
            if (should_stop()) {
                make_error(stopping.load() ? "worker_stopping" : "cancelled",
                    "Logical model turn was cancelled before native Context validation.");
                return true;
            }

            http_request.body = generation.dump();
            http_request.context_stage.reset();
            auto context_decision = std::make_shared<json>();
            if (has_context_source) {
                auto context_control = std::make_shared<server_http_req::context_stage_control>();
                context_control->model_turn_request_id = active_request_id;
                context_control->turn_id = turn_id;
                context_control->stage_id = stage_id;
                context_control->stage_sequence = stage_sequence;
                context_control->candidate_revision = candidate_revision;
                context_control->decision = context_decision;
                context_control->validate = [this, &emit_event, context_decision,
                        active_request_id, turn_id, stage_id, stage_sequence, candidate_revision](
                        const json & measurements, json & decision, std::string & error) {
                    if (!begin_context_operation(
                            active_request_id, turn_id, stage_id, stage_sequence,
                            candidate_revision, context_gate::validate, error)) {
                        return false;
                    }
                    json event = {
                        {"type", "context_validate"},
                        {"stage_id", stage_id},
                        {"stage_sequence", stage_sequence},
                        {"candidate_revision", candidate_revision},
                    };
                    for (auto it = measurements.begin(); it != measurements.end(); ++it) {
                        event[it.key()] = it.value();
                    }
                    SRV_DBG("CONTEXT_TRACE phase=validate_event_emit request=%llu turn=%s stage=%s sequence=%llu revision=%llu measurements=%s\n",
                            static_cast<unsigned long long>(active_request_id), turn_id.c_str(),
                            stage_id.c_str(), static_cast<unsigned long long>(stage_sequence),
                            static_cast<unsigned long long>(candidate_revision), event.dump().c_str());
                    if (!emit_event(std::move(event))) {
                        error = "Failed to emit the native Context validation event.";
                        return false;
                    }
                    if (!wait_for_context_reply(
                            active_request_id, turn_id, stage_id, stage_sequence,
                            candidate_revision, context_gate::validate, decision, error)) {
                        return false;
                    }
                    *context_decision = decision;
                    SRV_DBG("CONTEXT_TRACE phase=validate_reply_received request=%llu turn=%s stage=%s sequence=%llu revision=%llu decision=%s\n",
                            static_cast<unsigned long long>(active_request_id), turn_id.c_str(),
                            stage_id.c_str(), static_cast<unsigned long long>(stage_sequence),
                            static_cast<unsigned long long>(candidate_revision),
                            decision.value("decision", std::string("missing")).c_str());
                    return true;
                };
                http_request.context_stage = std::move(context_control);
            }

            try {
                http_response = routes.post_chat_completions(http_request);
            } catch (const std::exception & e) {
                make_error("worker_exception", e.what());
                return true;
            } catch (...) {
                make_error("worker_exception", "Unknown exception while starting a model-turn inference round.");
                return true;
            }

            if (should_stop()) {
                if (http_response) {
                    http_response->on_complete();
                }
                make_error(
                    stopping.load() ? "worker_stopping" : "cancelled",
                    stopping.load()
                        ? "Worker shutdown interrupted native Context validation."
                        : "Logical model turn was cancelled.");
                return true;
            }

            if (has_context_source && !context_decision->is_null()) {
                const std::string outcome = context_decision->value("decision", std::string());
                if (outcome == "revise") {
                    SRV_DBG("CONTEXT_TRACE phase=revision_requested request=%llu turn=%s stage=%s sequence=%llu revision=%llu messages=%zu\n",
                            static_cast<unsigned long long>(active_request_id), turn_id.c_str(),
                            stage_id.c_str(), static_cast<unsigned long long>(stage_sequence),
                            static_cast<unsigned long long>(candidate_revision),
                            context_decision->contains("messages")
                                && (*context_decision)["messages"].is_array()
                                ? (*context_decision)["messages"].size() : 0);
                    if (http_response) {
                        http_response->on_complete();
                        make_error("context_internal_error",
                            "A revised Context candidate unexpectedly produced a route response.");
                        return true;
                    }
                    if (!context_decision->contains("messages")
                            || !(*context_decision)["messages"].is_array()) {
                        make_error("context_internal_error",
                            "Context revision did not return a messages array.");
                        return true;
                    }
                    if (candidate_revision >= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                        make_error("context_internal_error",
                            "Context candidate revision cannot advance beyond the supported range.");
                        return true;
                    }
                    messages = (*context_decision)["messages"];
                    context_provenance = context_decision->value(
                        "provenance", context_provenance);
                    generation["messages"] = messages;
                    ++candidate_revision;
                    SRV_DBG("CONTEXT_TRACE phase=revision_applied request=%llu turn=%s stage=%s sequence=%llu next_revision=%llu messages=%zu\n",
                            static_cast<unsigned long long>(active_request_id), turn_id.c_str(),
                            stage_id.c_str(), static_cast<unsigned long long>(stage_sequence),
                            static_cast<unsigned long long>(candidate_revision), messages.size());
                    continue;
                }
                if (outcome == "fail") {
                    SRV_DBG("CONTEXT_TRACE phase=validation_failed request=%llu turn=%s stage=%s sequence=%llu revision=%llu error=%s\n",
                            static_cast<unsigned long long>(active_request_id), turn_id.c_str(),
                            stage_id.c_str(), static_cast<unsigned long long>(stage_sequence),
                            static_cast<unsigned long long>(candidate_revision),
                            context_decision->value("error", json::object()).dump().c_str());
                    if (http_response) {
                        http_response->on_complete();
                    }
                    const json error = context_decision->value("error", json::object());
                    make_error(
                        error.is_object()
                            ? error.value("code", std::string("context_internal_error"))
                            : std::string("context_internal_error"),
                        error.is_object()
                            ? error.value("message", std::string("Context validation failed."))
                            : std::string("Context validation failed."),
                        error.is_object() ? error.value("details", json::object()) : json::object());
                    return true;
                }
                if (outcome == "accept") {
                    SRV_DBG("CONTEXT_TRACE phase=validation_accepted request=%llu turn=%s stage=%s sequence=%llu revision=%llu\n",
                            static_cast<unsigned long long>(active_request_id), turn_id.c_str(),
                            stage_id.c_str(), static_cast<unsigned long long>(stage_sequence),
                            static_cast<unsigned long long>(candidate_revision));
                }
                if (outcome != "accept") {
                    if (http_response) {
                        http_response->on_complete();
                    }
                    make_error("context_internal_error",
                        "Context validation returned an unsupported decision.");
                    return true;
                }
            }

            if (!http_response) {
                make_error("empty_response", "Native chat-completion route returned no response.");
                return true;
            }
            if (http_response->status < 200 || http_response->status >= 300) {
                const int status = http_response->status;
                const std::string body = http_response->data;
                http_response->on_complete();
                const json body_json = json::parse_no_throw(body);
                std::string message = "Native chat-completion route failed.";
                if (!body_json.is_discarded() && body_json.is_object()
                        && body_json.contains("error") && body_json["error"].is_object()
                        && body_json["error"].contains("message") && body_json["error"]["message"].is_string()) {
                    message = body_json["error"]["message"].get<std::string>();
                }
                if (!body_json.is_discarded() && body_json.is_object()
                        && body_json.contains("error") && body_json["error"].is_object()
                        && body_json["error"].contains("context_error")
                        && body_json["error"]["context_error"].is_object()) {
                    const json context_error = body_json["error"]["context_error"];
                    make_error(
                        context_error.value("code", std::string("context_internal_error")),
                        context_error.value("message", message),
                        context_error.value("details", json::object()));
                } else if (should_stop()) {
                    make_error("cancelled", "Logical model turn was cancelled.");
                } else {
                    make_error("inference_error", message + " (HTTP " + std::to_string(status) + ")");
                }
                return true;
            }
            if (!http_response->is_stream()) {
                http_response->on_complete();
                make_error("unexpected_response", "Native model-turn inference did not return a stream.");
                return true;
            }
            break;
        }

        server_ipc_sse_accumulator accumulator;
        std::string round_text;
        std::vector<json> round_tool_calls;
        json round_usage = json::object();
        json round_timings = json::object();
        bool round_complete = false;
        std::string finish_reason;
        std::string stream_error;

        auto consume_events = [&](const std::vector<json> & events) -> bool {
            for (const auto & event : events) {
                const std::string type = event.value("type", "");
                if (type == "text_delta" || type == "reasoning_delta") {
                    const std::string text = event.value("text", "");
                    if (type == "text_delta") {
                        round_text += text;
                    }
                    if (!emit_event({{"type", type}, {"text", text}})) {
                        return false;
                    }
                } else if (type == "tool_calls") {
                    if (!event.contains("tool_calls") || !event["tool_calls"].is_array()) {
                        stream_error = "Native SSE accumulator returned an invalid Tool-call batch.";
                        return false;
                    }
                    round_tool_calls.clear();
                    round_tool_calls.reserve(event["tool_calls"].size());
                    for (size_t i = 0; i < event["tool_calls"].size(); ++i) {
                        round_tool_calls.push_back(event["tool_calls"][i]);
                    }
                    std::vector<std::string> ids;
                    ids.reserve(round_tool_calls.size());
                    for (const auto & call : round_tool_calls) {
                        if (!call.is_object() || !call.contains("id") || !call["id"].is_string()
                                || !call.contains("function") || !call["function"].is_object()
                                || !call["function"].contains("name") || !call["function"]["name"].is_string()
                                || !call["function"].contains("arguments") || !call["function"]["arguments"].is_object()) {
                            stream_error = "Native SSE accumulator returned an incomplete Tool call.";
                            return false;
                        }
                        ids.push_back(call["id"].get<std::string>());
                    }
                    if (!register_tool_calls(turn_id, ids, stream_error)) {
                        return false;
                    }
                    for (const auto & call : round_tool_calls) {
                        if (!emit_event({
                                {"type", "tool_call"},
                                {"tool_call_id", call["id"]},
                                {"name", call["function"]["name"]},
                                {"arguments", call["function"]["arguments"]},
                            })) {
                            return false;
                        }
                    }
                } else if (type == "round_usage") {
                    round_usage = event.value("usage", json::object());
                    round_timings = event.value("timings", json::object());
                } else if (type == "round_complete") {
                    round_complete = true;
                    finish_reason = event.value("finish_reason", "");
                }
            }
            return true;
        };

        std::string chunk;
        bool stream_ok = true;
        while (true) {
            chunk.clear();
            const bool has_more = http_response->next(chunk);
            if (!chunk.empty()) {
                std::vector<json> events;
                if (!accumulator.feed(chunk, events, stream_error) || !consume_events(events)) {
                    stream_ok = false;
                    break;
                }
            }
            if (!has_more) {
                break;
            }
        }
        if (stream_ok) {
            std::vector<json> events;
            stream_ok = accumulator.finish(events, stream_error) && consume_events(events);
        }
        http_response->on_complete();
        http_response.reset();

        if (!stream_ok) {
            if (should_stop()) {
                make_error("cancelled", "Logical model turn was cancelled.");
            } else {
                make_error("invalid_stream", stream_error.empty()
                        ? "Native model-turn stream could not be processed."
                        : stream_error);
            }
            return true;
        }
        if (should_stop()) {
            make_error("cancelled", "Logical model turn was cancelled.");
            return true;
        }
        if (!round_complete) {
            make_error("incomplete_stream", "Native model-turn stream ended without a round-completion event.");
            return true;
        }
        int64_t round_prompt_tokens = 0;
        int64_t round_completion_tokens = 0;
        int64_t round_reasoning_tokens = 0;
        if (round_usage.contains("prompt_tokens") && round_usage["prompt_tokens"].is_number_integer()) {
            round_prompt_tokens = round_usage["prompt_tokens"].get<int64_t>();
            total_prompt_tokens += round_prompt_tokens;
            has_prompt_usage = true;
        }
        if (round_usage.contains("completion_tokens") && round_usage["completion_tokens"].is_number_integer()) {
            round_completion_tokens = round_usage["completion_tokens"].get<int64_t>();
            total_completion_tokens += round_completion_tokens;
            has_completion_usage = true;
        }
        if (round_usage.contains("reasoning_tokens") && round_usage["reasoning_tokens"].is_number_integer()) {
            round_reasoning_tokens = round_usage["reasoning_tokens"].get<int64_t>();
            total_reasoning_tokens += round_reasoning_tokens;
            has_reasoning_usage = true;
        }
        if (round_timings.contains("predicted_ms") && round_timings["predicted_ms"].is_number()) {
            total_predicted_ms += round_timings["predicted_ms"].get<double>();
            has_predicted_ms = true;
        }
        if (enforce_max_tokens) {
            remaining_max_tokens = std::max<int64_t>(0, remaining_max_tokens - round_completion_tokens);
            generation["max_tokens"] = remaining_max_tokens;
        }
        if (enforce_reasoning_budget) {
            remaining_reasoning_budget = std::max<int64_t>(0, remaining_reasoning_budget - round_reasoning_tokens);
            generation["reasoning_budget_tokens"] = remaining_reasoning_budget;
        }

        SRV_DBG("CHAT_TRACE ipc_request=%llu turn=%s stage=llama_round_complete finish_reason=%s text_bytes=%zu tool_calls=%zu round_prompt_tokens=%lld round_completion_tokens=%lld round_reasoning_tokens=%lld remaining_max_tokens=%lld remaining_reasoning_budget=%lld",
                static_cast<unsigned long long>(active_request_id),
                turn_id.c_str(),
                finish_reason.c_str(),
                round_text.size(),
                round_tool_calls.size(),
                static_cast<long long>(round_prompt_tokens),
                static_cast<long long>(round_completion_tokens),
                static_cast<long long>(round_reasoning_tokens),
                static_cast<long long>(remaining_max_tokens),
                static_cast<long long>(remaining_reasoning_budget));
        for (const auto & call : round_tool_calls) {
            SRV_DBG("CHAT_TRACE ipc_request=%llu turn=%s stage=llama_structured_tool_call call=%s",
                    static_cast<unsigned long long>(active_request_id),
                    turn_id.c_str(),
                    call.dump().c_str());
        }

        if (!round_tool_calls.empty()) {
            json assistant_tool_calls = json::array();
            for (const auto & call : round_tool_calls) {
                assistant_tool_calls.push_back({
                    {"id", call["id"]},
                    {"type", "function"},
                    {"function", {
                        {"name", call["function"]["name"]},
                        {"arguments", call["function"]["arguments"].dump()},
                    }},
                });
            }
            messages.push_back({
                {"role", "assistant"},
                {"content", round_text.empty() ? json(nullptr) : json(round_text)},
                {"tool_calls", std::move(assistant_tool_calls)},
            });
            if (!emit_event({{"type", "status"}, {"status", "waiting_for_tool_results"}})) {
                return false;
            }
            std::vector<json> results;
            if (!wait_for_tool_results(turn_id, [&]() {
                    std::vector<std::string> ids;
                    ids.reserve(round_tool_calls.size());
                    for (const auto & call : round_tool_calls) {
                        ids.push_back(call["id"].get<std::string>());
                    }
                    return ids;
                }(), results, turn_error)) {
                make_error(should_stop() ? "cancelled" : "tool_result_wait_failed", turn_error);
                return true;
            }
            for (const auto & result : results) {
                messages.push_back({
                    {"role", "tool"},
                    {"tool_call_id", result["tool_call_id"]},
                    {"content", result["content"]},
                });
                active_tool_results.push_back({
                    {"tool_call_id", result["tool_call_id"]},
                    {"status", result["status"]},
                });
            }
            if (enforce_max_tokens && remaining_max_tokens <= 0) {
                response = {
                    {"version", IPC_PROTOCOL_VERSION},
                    {"id", request_id},
                    {"ok", true},
                    {"result", {
                        {"turn_id", turn_id},
                        {"status", "completed"},
                        {"message", {{"role", "assistant"}, {"content", round_text}}},
                        {"usage", aggregate_usage()},
                        {"timings", aggregate_timings()},
                        {"finish_reason", "length"},
                    }},
                };
                return true;
            }
            generation["messages"] = messages;
            continue;
        }

        response = {
            {"version", IPC_PROTOCOL_VERSION},
            {"id", request_id},
            {"ok", true},
            {"result", {
                {"turn_id", turn_id},
                {"status", "completed"},
                {"message", {{"role", "assistant"}, {"content", round_text}}},
                {"usage", aggregate_usage()},
                {"timings", aggregate_timings()},
                {"finish_reason", finish_reason},
            }},
        };
        return true;
    }
}

bool server_ipc_context::dispatch(const json & request, json & response) {
    if (!request.is_object()
            || !request.contains("version")
            || !request["version"].is_number_integer()
            || request["version"] != IPC_PROTOCOL_VERSION
            || !request.contains("id")
            || !valid_request_id(request["id"])
            || !request.contains("command")
            || !request["command"].is_string()) {
        SRV_ERR("%s", "invalid betterVRAMd IPC request envelope\n");
        return false;
    }

    const json request_id = request["id"];
    const std::string command = request["command"].get<std::string>();
    const json payload = request.value("payload", json::object());
    if (!payload.is_object()) {
        response = {
            {"version", IPC_PROTOCOL_VERSION},
            {"id", request_id},
            {"ok", false},
            {"error", {{"code", "invalid_payload"}, {"message", "Worker command payload must be a JSON object."}}},
        };
        return true;
    }

    if (command == "shutdown") {
        response = {
            {"version", IPC_PROTOCOL_VERSION},
            {"id", request_id},
            {"ok", true},
            {"result", {{"status", "stopping"}}},
        };
        return false;
    }

    if (command == "tool_result") {
        SRV_DBG("CHAT_TRACE ipc_request=%llu turn=%s stage=llama_tool_result_received payload=%s",
                static_cast<unsigned long long>(request_id.get<uint64_t>()),
                payload.value("turn_id", std::string()).c_str(),
                payload.dump().c_str());
        if (!payload.contains("turn_id") || !payload["turn_id"].is_string()
                || payload["turn_id"].get<std::string>().empty()
                || !payload.contains("tool_call_id") || !payload["tool_call_id"].is_string()
                || payload["tool_call_id"].get<std::string>().empty()
                || !payload.contains("status") || !payload["status"].is_string()
                || !payload.contains("content") || !payload["content"].is_string()) {
            response = ipc_error("invalid_payload", "Tool result requires non-empty turn_id, tool_call_id, status, and string content fields.");
            response["id"] = request_id;
            return true;
        }
        const std::string turn_id = payload["turn_id"].get<std::string>();
        const std::string tool_call_id = payload["tool_call_id"].get<std::string>();
        const std::string status = payload["status"].get<std::string>();
        if (status != "completed" && status != "denied" && status != "failed") {
            response = ipc_error("invalid_payload", "Tool result status must be completed, denied, or failed.");
            response["id"] = request_id;
            return true;
        }

        {
            std::lock_guard<std::mutex> lock(turn_mutex);
            const auto turn = pending_turns.find(turn_id);
            if (turn == pending_turns.end()) {
                response = ipc_error("unknown_turn", "The logical turn is not active.");
                response["id"] = request_id;
                return true;
            }
            const auto pending = turn->second.tool_results.find(tool_call_id);
            if (pending == turn->second.tool_results.end()) {
                response = ipc_error("unknown_tool_call", "The Tool call is not pending for this logical turn.");
                response["id"] = request_id;
                return true;
            }
            if (pending->second.has_value()) {
                response = ipc_error("duplicate_tool_result", "A result was already accepted for this Tool call.");
                response["id"] = request_id;
                return true;
            }
            pending->second = json{
                {"turn_id", turn_id},
                {"tool_call_id", tool_call_id},
                {"status", status},
                {"content", payload["content"]},
            };
        }
        turn_condition.notify_all();
        response = {
            {"version", IPC_PROTOCOL_VERSION},
            {"id", request_id},
            {"ok", true},
            {"result", {{"accepted", true}, {"turn_id", turn_id}, {"tool_call_id", tool_call_id}}},
        };
        return true;
    }

    if (command == "context_prepared" || command == "context_decision") {
        const bool is_prepared = command == "context_prepared";
        const json model_turn_id_value = payload.contains("model_turn_request_id")
            ? payload["model_turn_request_id"] : json();
        const json stage_sequence_value = payload.contains("stage_sequence")
            ? payload["stage_sequence"] : json();
        const json candidate_revision_value = payload.contains("candidate_revision")
            ? payload["candidate_revision"] : json();
        if (!valid_request_id(model_turn_id_value)
                || !payload.contains("turn_id") || !valid_nonempty_string(payload["turn_id"])
                || !payload.contains("stage_id") || !valid_nonempty_string(payload["stage_id"])
                || !valid_nonnegative_integer(stage_sequence_value)
                || stage_sequence_value == 0
                || !valid_nonnegative_integer(candidate_revision_value)) {
            response = ipc_error("invalid_payload",
                "Context replies require model_turn_request_id, turn_id, stage_id, positive stage_sequence, and non-negative candidate_revision.");
            response["id"] = request_id;
            return true;
        }

        const uint64_t model_turn_request_id = model_turn_id_value.get<uint64_t>();
        const uint64_t stage_sequence = stage_sequence_value.get<uint64_t>();
        const uint64_t candidate_revision = candidate_revision_value.get<uint64_t>();
        const std::string turn_id = payload["turn_id"].get<std::string>();
        const std::string stage_id = payload["stage_id"].get<std::string>();
        std::string outcome;
        json reply = payload;
        SRV_DBG("CONTEXT_TRACE phase=reply_received request=%llu turn=%s command=%s stage=%s sequence=%llu revision=%llu\n",
                static_cast<unsigned long long>(model_turn_request_id), turn_id.c_str(),
                command.c_str(), stage_id.c_str(),
                static_cast<unsigned long long>(stage_sequence),
                static_cast<unsigned long long>(candidate_revision));

        if (is_prepared) {
            if (!payload.contains("outcome") || !payload["outcome"].is_string()) {
                response = ipc_error("invalid_payload", "context_prepared requires an outcome.");
                response["id"] = request_id;
                return true;
            }
            outcome = payload["outcome"].get<std::string>();
            if (outcome == "ready") {
                if (!payload.contains("messages") || !payload["messages"].is_array()) {
                    response = ipc_error("invalid_payload", "A ready context_prepared reply requires a messages array.");
                    response["id"] = request_id;
                    return true;
                }
            } else if (outcome == "fail") {
                if (!payload.contains("error") || !valid_error_envelope(payload["error"])) {
                    response = ipc_error("invalid_payload", "A failed context_prepared reply requires an error object with code and message.");
                    response["id"] = request_id;
                    return true;
                }
            } else {
                response = ipc_error("invalid_payload", "context_prepared outcome must be ready or fail.");
                response["id"] = request_id;
                return true;
            }
        } else {
            if (!payload.contains("decision") || !payload["decision"].is_string()) {
                response = ipc_error("invalid_payload", "context_decision requires a decision.");
                response["id"] = request_id;
                return true;
            }
            outcome = payload["decision"].get<std::string>();
            if (outcome == "revise") {
                if (!payload.contains("messages") || !payload["messages"].is_array()) {
                    response = ipc_error("invalid_payload", "A revise context_decision requires a replacement messages array.");
                    response["id"] = request_id;
                    return true;
                }
            } else if (outcome == "fail") {
                if (!payload.contains("error") || !valid_error_envelope(payload["error"])) {
                    response = ipc_error("invalid_payload", "A failed context_decision requires an error object with code and message.");
                    response["id"] = request_id;
                    return true;
                }
            } else if (outcome != "accept") {
                response = ipc_error("invalid_payload", "context_decision must be accept, revise, or fail.");
                response["id"] = request_id;
                return true;
            }
        }

        {
            std::lock_guard<std::mutex> context_lock(context_mutex);
            {
                std::lock_guard<std::mutex> cancellation_lock(cancellation_mutex);
                if (stopping.load()) {
                    response = ipc_error("worker_stopping", "Worker shutdown is in progress.");
                    response["id"] = request_id;
                    return true;
                }
                if (active_request_ids.count(model_turn_request_id) == 0) {
                    SRV_DBG("CONTEXT_TRACE phase=reply_rejected request=%llu turn=%s command=%s stage=%s sequence=%llu revision=%llu reason=originating_turn_not_active\n",
                            static_cast<unsigned long long>(model_turn_request_id), turn_id.c_str(),
                            command.c_str(), stage_id.c_str(),
                            static_cast<unsigned long long>(stage_sequence),
                            static_cast<unsigned long long>(candidate_revision));
                    response = ipc_error("unknown_model_turn", "The originating model-turn request is not active.");
                    response["id"] = request_id;
                    return true;
                }
                if (cancelled_request_ids.count(model_turn_request_id) != 0) {
                    response = ipc_error("cancelled", "The originating model-turn request was cancelled.");
                    response["id"] = request_id;
                    return true;
                }
            }

            const auto active_request = pending_context_operations.find(model_turn_request_id);
            if (active_request == pending_context_operations.end()) {
                SRV_DBG("CONTEXT_TRACE phase=reply_rejected request=%llu turn=%s command=%s stage=%s sequence=%llu revision=%llu reason=no_pending_operations\n",
                        static_cast<unsigned long long>(model_turn_request_id), turn_id.c_str(),
                        command.c_str(), stage_id.c_str(),
                        static_cast<unsigned long long>(stage_sequence),
                        static_cast<unsigned long long>(candidate_revision));
                response = ipc_error("context_operation_not_pending", "No Context operation is pending for the originating model-turn request.");
                response["id"] = request_id;
                return true;
            }
            const context_gate expected_gate = is_prepared ? context_gate::prepare : context_gate::validate;
            const std::string operation_key = stage_id
                + (is_prepared ? "\x1fprepare\x1f" : "\x1fvalidate\x1f")
                + std::to_string(candidate_revision);
            auto active_stage = active_request->second.find(operation_key);
            if (active_stage == active_request->second.end()) {
                const auto same_gate = std::find_if(
                    active_request->second.begin(), active_request->second.end(),
                    [&stage_id, &turn_id, expected_gate](const auto & item) {
                        return item.second.stage_id == stage_id
                            && item.second.turn_id == turn_id
                            && item.second.gate == expected_gate;
                    });
                if (same_gate != active_request->second.end()) {
                    response = ipc_error("context_correlation_mismatch", "The Context reply candidate revision does not match the pending operation.");
                } else {
                    const auto other_gate = std::find_if(
                        active_request->second.begin(), active_request->second.end(),
                        [&stage_id, &turn_id](const auto & item) {
                            return item.second.stage_id == stage_id && item.second.turn_id == turn_id;
                        });
                    if (other_gate != active_request->second.end()) {
                        response = ipc_error("context_wrong_gate", "The Context reply command does not match the pending gate.");
                    } else {
                        response = ipc_error("context_stage_not_pending", "The Context stage is not pending.");
                    }
                }
                SRV_DBG("CONTEXT_TRACE phase=reply_rejected request=%llu turn=%s command=%s stage=%s sequence=%llu revision=%llu reason=stage_or_gate_or_revision_mismatch error=%s\n",
                        static_cast<unsigned long long>(model_turn_request_id), turn_id.c_str(),
                        command.c_str(), stage_id.c_str(),
                        static_cast<unsigned long long>(stage_sequence),
                        static_cast<unsigned long long>(candidate_revision),
                        response.value("message", std::string()).c_str());
                response["id"] = request_id;
                return true;
            }
            auto & pending = active_stage->second;
            if (pending.turn_id != turn_id || pending.stage_sequence != stage_sequence
                    || pending.candidate_revision != candidate_revision) {
                response = ipc_error("context_correlation_mismatch", "The Context reply does not match the pending stage, sequence, or candidate revision.");
                response["id"] = request_id;
                return true;
            }
            if (pending.gate != expected_gate) {
                response = ipc_error("context_wrong_gate", "The Context reply command does not match the pending gate.");
                response["id"] = request_id;
                return true;
            }
            if (pending.reply.has_value() || pending.consumed) {
                response = ipc_error("duplicate_context_reply", "A reply was already accepted for this Context operation.");
                response["id"] = request_id;
                return true;
            }
            pending.reply = std::move(reply);
            SRV_DBG("CONTEXT_TRACE phase=reply_accepted request=%llu turn=%s command=%s stage=%s sequence=%llu revision=%llu outcome=%s pending_operations=%zu\n",
                    static_cast<unsigned long long>(model_turn_request_id), turn_id.c_str(),
                    command.c_str(), stage_id.c_str(),
                    static_cast<unsigned long long>(stage_sequence),
                    static_cast<unsigned long long>(candidate_revision), outcome.c_str(),
                    active_request->second.size());
        }
        context_condition.notify_all();
        response = {
            {"version", IPC_PROTOCOL_VERSION},
            {"id", request_id},
            {"ok", true},
            {"result", {
                {"accepted", true},
                {"model_turn_request_id", model_turn_request_id},
                {"turn_id", turn_id},
                {"stage_id", stage_id},
                {"stage_sequence", stage_sequence},
                {"candidate_revision", candidate_revision},
            }},
        };
        return true;
    }

    if (command == "model_turn") {
        return dispatch_model_turn(request_id, payload, response);
    }

    server_http_context::handler_t handler;
    std::string path;
    if (command == "summary") {
        const bool has_valid_shape =
            payload.is_object()
            && payload.contains("message")
            && valid_nonempty_string(payload["message"])
            && (payload.size() == 1
                || (payload.size() == 2
                    && payload.contains("role")
                    && payload["role"].is_string()));
        if (!has_valid_shape) {
            response = ipc_error("invalid_payload",
                "Summary requires a non-empty string field 'message' and an optional string field 'role'.");
            response["id"] = request_id;
            return true;
        }
        if (payload.contains("role")
                && payload["role"] != "user"
                && payload["role"] != "assistant") {
            response = ipc_error("invalid_payload",
                "Summary role must be either 'user' or 'assistant'.");
            response["id"] = request_id;
            return true;
        }
        handler = routes.post_summary;
        path = "/internal/summary";
    } else if (command == "completion") {
        if (payload.contains("stream") && !payload["stream"].is_boolean()) {
            response = ipc_error("invalid_payload", "Completion 'stream' must be a boolean.");
            response["id"] = request_id;
            return true;
        }
        handler = routes.post_completions;
        path = "/completion";
    } else if (command == "chat_completion") {
        if (payload.contains("stream") && !payload["stream"].is_boolean()) {
            response = ipc_error("invalid_payload", "Chat completion 'stream' must be a boolean.");
            response["id"] = request_id;
            return true;
        }
        handler = routes.post_chat_completions;
        path = "/v1/chat/completions";
    } else if (command == "apply_template") {
        handler = routes.post_apply_template;
        path = "/apply-template";
    } else if (command == "tokenize") {
        handler = routes.post_tokenize;
        path = "/tokenize";
    } else if (command == "chat_completion_input_tokens") {
        handler = routes.post_chat_completions_tok;
        path = "/v1/chat/completions/input_tokens";
    } else if (command == "props") {
        // Model/template capabilities are available even while the worker sleeps.
        handler = routes.get_props;
        path = "/props";
    } else if (command == "sleep") {
        handler = routes.post_model_sleep;
        path = "/internal/sleep";
    } else if (command == "wake") {
        handler = routes.post_model_wake;
        path = "/internal/wake";
    } else {
        response = ipc_error("unknown_command", "Unknown worker command: " + command);
        response["id"] = request_id;
        return true;
    }

    if (!handler) {
        response = ipc_error("command_unavailable", "The requested worker command is unavailable.");
        response["id"] = request_id;
        return true;
    }

    const bool is_completion = command == "completion" || command == "chat_completion";
    if (payload.contains("diagnostics") && !payload["diagnostics"].is_boolean()) {
        response = ipc_error("invalid_payload", "Completion 'diagnostics' must be a boolean.");
        response["id"] = request_id;
        return true;
    }
    const bool diagnostics_enabled = is_completion && payload.value("diagnostics", false);
    const uint64_t active_request_id = request_id.get<uint64_t>();
    std::function<bool()> should_stop = [this, active_request_id]() {
        if (stopping.load() || peer_closed()) {
            return true;
        }
        std::lock_guard<std::mutex> lock(cancellation_mutex);
        return cancelled_request_ids.count(active_request_id) != 0;
    };
    json http_payload = payload;
    http_payload.erase("diagnostics");
    server_http_req http_request {
        {},
        {},
        path,
        "",
        http_payload.dump(),
        {},
        should_stop,
        active_request_id,
        diagnostics_enabled ? std::function<void(const json &)>([this, request_id](const json & data) {
            write_frame({
                {"version", IPC_PROTOCOL_VERSION},
                {"id", request_id},
                {"event", "diagnostic"},
                {"data", data},
            });
        }) : std::function<void(const json &)>{},
    };

    server_http_res_ptr http_response;
    try {
        http_response = handler(http_request);
    } catch (const std::exception & e) {
        response = ipc_error("worker_exception", e.what());
        response["id"] = request_id;
        return true;
    } catch (...) {
        response = ipc_error("worker_exception", "Unknown worker exception.");
        response["id"] = request_id;
        return true;
    }

    if (!http_response) {
        response = ipc_error("empty_response", "Worker command returned no response.");
        response["id"] = request_id;
        return true;
    }

    if (http_response->is_stream()) {
        if (!is_completion || !payload.value("stream", false)) {
            http_response->on_complete();
            response = ipc_error("unexpected_stream", "Only explicitly requested completion streams are supported over worker IPC.");
            response["id"] = request_id;
            return true;
        }

        // Streaming chunks are independent, request-correlated IPC events.
        // The final ordinary response frame closes this request's stream; other
        // requests continue using the multiplexed control channel concurrently.
        std::string chunk;
        bool stream_ok = true;
        do {
            chunk.clear();
            const bool has_more = http_response->next(chunk);
            if (!chunk.empty()) {
                stream_ok = write_frame({
                    {"version", IPC_PROTOCOL_VERSION},
                    {"id", request_id},
                    {"event", "chunk"},
                    {"data", chunk},
                });
            }
            if (!stream_ok || !has_more) {
                break;
            }
        } while (true);

        http_response->on_complete();
        http_response.reset();
        if (!stream_ok) {
            return false;
        }

        bool was_cancelled = false;
        {
            std::lock_guard<std::mutex> lock(cancellation_mutex);
            was_cancelled = cancelled_request_ids.erase(active_request_id) != 0;
        }
        if (was_cancelled) {
            response = ipc_error("cancelled", "Inference request was cancelled.");
            response["id"] = request_id;
            return true;
        }
        if (stopping.load() || peer_closed()) {
            return false;
        }
        response = {
            {"version", IPC_PROTOCOL_VERSION},
            {"id", request_id},
            {"ok", true},
            {"result", {{"streamed", true}}},
        };
        return true;
    }

    const int status = http_response->status;
    const std::string body = http_response->data;
    http_response->on_complete();
    http_response.reset();

    bool was_cancelled = false;
    {
        std::lock_guard<std::mutex> lock(cancellation_mutex);
        was_cancelled = cancelled_request_ids.erase(active_request_id) != 0;
    }
    if (was_cancelled) {
        response = ipc_error("cancelled", "Inference request was cancelled.");
        response["id"] = request_id;
        return true;
    }

    if (stopping.load() || peer_closed()) {
        return false;
    }

    const json body_json = json::parse_no_throw(body);
    if (body_json.is_discarded() || !body_json.is_object()) {
        response = ipc_error("invalid_worker_response", "Worker handler returned an invalid JSON response.");
        response["id"] = request_id;
        return true;
    }

    if (status < 200 || status >= 300) {
        json error = body_json.value("error", body_json);
        std::string code = "worker_error";
        std::string message = "Worker command failed.";
        if (error.is_object()) {
            if (error.contains("type") && error["type"].is_string()) {
                code = error["type"].get<std::string>();
            } else if (error.contains("code")) {
                code = error["code"].is_string()
                    ? error["code"].get<std::string>()
                    : error["code"].dump();
            }
            if (error.contains("message") && error["message"].is_string()) {
                message = error["message"].get<std::string>();
            }
        }
        response = {
            {"version", IPC_PROTOCOL_VERSION},
            {"id", request_id},
            {"ok", false},
            {"error", {{"code", code}, {"message", message}, {"status", status}}},
        };
        return true;
    }

    if (command == "summary") {
        if (!body_json.contains("content") || !body_json["content"].is_string()
                || body_json["content"].get<std::string>().empty()) {
            response = ipc_error("invalid_summary_response",
                "Summary inference returned no non-empty summary content.");
            response["id"] = request_id;
            return true;
        }

        const json summary_metadata = body_json.value("summary_metrics", json::object());
        const json timings = body_json.value("timings", json::object());
        const auto is_nonnegative_integer = [](const json & value) {
            return value.is_number_integer() && !value.is_boolean()
                && value.get<int64_t>() >= 0;
        };
        if (!summary_metadata.is_object()
                || !summary_metadata.contains("source_tokens")
                || !is_nonnegative_integer(summary_metadata["source_tokens"])
                || !summary_metadata.contains("target_tokens")
                || !is_nonnegative_integer(summary_metadata["target_tokens"])
                || !body_json.contains("tokens_evaluated")
                || !is_nonnegative_integer(body_json["tokens_evaluated"])
                || !body_json.contains("tokens_predicted")
                || !is_nonnegative_integer(body_json["tokens_predicted"])
                || !timings.is_object()
                || !timings.contains("prompt_ms") || !timings["prompt_ms"].is_number()
                || !timings.contains("predicted_ms") || !timings["predicted_ms"].is_number()
                || !body_json.contains("stop_type") || !body_json["stop_type"].is_string()
                || !body_json.contains("truncated") || !body_json["truncated"].is_boolean()) {
            response = ipc_error("invalid_summary_response",
                "Summary inference returned incomplete or invalid summary metrics.");
            response["id"] = request_id;
            return true;
        }

        const int64_t source_tokens = summary_metadata["source_tokens"].get<int64_t>();
        const int64_t target_tokens = summary_metadata["target_tokens"].get<int64_t>();
        const int64_t prompt_tokens = body_json["tokens_evaluated"].get<int64_t>();
        const int64_t generated_tokens = body_json["tokens_predicted"].get<int64_t>();
        if (source_tokens < 2 || target_tokens != source_tokens + 2
                || prompt_tokens < 1) {
            response = ipc_error("invalid_summary_response",
                "Summary inference returned inconsistent token counts.");
            response["id"] = request_id;
            return true;
        }

        const std::string stop_reason = body_json["stop_type"].get<std::string>();
        const bool truncated = body_json["truncated"].get<bool>();
        // The extra two generated tokens are a detection margin, not part of
        // the accepted summary. Equal-length summaries are valid; anything
        // longer than the source must be rejected even if generation stopped
        // normally before exhausting the larger detection allowance.
        const bool within_budget = generated_tokens <= source_tokens;
        const bool stopped_normally = stop_reason == "eos" || stop_reason == "word";
        const bool complete = !truncated && within_budget && stopped_normally;
        const double compression_ratio_percent =
            static_cast<double>(generated_tokens) * 100.0 / static_cast<double>(source_tokens);

        const json metrics = {
            {"source_tokens", source_tokens},
            {"prompt_tokens", prompt_tokens},
            {"target_tokens", target_tokens},
            {"generated_tokens", generated_tokens},
            {"compression_ratio_percent", compression_ratio_percent},
            {"prompt_processing_duration_ms", timings["prompt_ms"]},
            {"generation_duration_ms", timings["predicted_ms"]},
            {"timings", timings},
            {"completion_status", complete ? "complete" : "incomplete"},
            {"stop_reason", stop_reason},
            {"truncated", truncated},
            {"within_token_budget", within_budget},
        };

        if (!complete) {
            response = ipc_error("summary_incomplete",
                "Summary generation did not finish normally within its output token budget.");
            response["id"] = request_id;
            response["error"]["details"] = {
                {"metrics", metrics},
                {"generated_content", body_json.value("content", std::string())},
            };
            return true;
        }

        response = {
            {"version", IPC_PROTOCOL_VERSION},
            {"id", request_id},
            {"ok", true},
            {"result", {
                {"summary", {
                    {"content", body_json["content"]},
                    {"metrics", metrics},
                }},
            }},
        };
        return true;
    }

    response = {
        {"version", IPC_PROTOCOL_VERSION},
        {"id", request_id},
        {"ok", true},
        {"result", body_json},
    };
    return true;
}

void server_ipc_context::run_control() {
#ifndef _WIN32
    while (!stopping.load()) {
        uint8_t encoded_id[8] = {};
        size_t offset = 0;
        while (offset < sizeof(encoded_id)) {
            const ssize_t count = recv(cancel_fd, encoded_id + offset, sizeof(encoded_id) - offset, 0);
            if (count == 0) {
                stopping.store(true);
                if (fd >= 0) { shutdown(fd, SHUT_RDWR); }
                return;
            }
            if (count < 0) {
                if (errno == EINTR) { continue; }
                if (!stopping.load()) {
                    stopping.store(true);
                    if (fd >= 0) { shutdown(fd, SHUT_RDWR); }
                }
                return;
            }
            offset += static_cast<size_t>(count);
        }
        uint64_t request_id = 0;
        for (uint8_t byte : encoded_id) {
            request_id = (request_id << 8) | byte;
        }
        if (request_id == 0) {
            SRV_WRN("%s", "ignoring invalid zero request ID on cancellation channel\n");
            continue;
        }
        {
            // Cancellation may arrive just before the request frame is
            // dispatched on the control thread. IDs are monotonic and are
            // removed by the request dispatcher after completion.
            std::lock_guard<std::mutex> lock(cancellation_mutex);
            cancelled_request_ids.insert(request_id);
        }
        turn_condition.notify_all();
        context_condition.notify_all();
        SRV_INF("betterVRAMd requested cancellation for inference request %llu\n",
                static_cast<unsigned long long>(request_id));
    }
#endif
}

void server_ipc_context::run() {
#ifndef _WIN32
    while (!stopping.load()) {
        json request;
        if (!read_frame(request)) {
            break;
        }

        // Shutdown is handled by the reader thread so no new dispatch can
        // race with process teardown. Ordinary commands are dispatched on
        // independent threads and their response frames are write-locked.
        const bool is_shutdown = request.is_object()
            && request.contains("command")
            && request["command"].is_string()
            && request["command"] == "shutdown";
        if (is_shutdown) {
            json response;
            dispatch(request, response);
            if (!response.is_null()) {
                write_frame(response);
            }
            break;
        }

        {
            std::lock_guard<std::mutex> lock(active_mutex);
            ++active_requests;
        }
        if (request.contains("id") && valid_request_id(request["id"])) {
            std::lock_guard<std::mutex> lock(cancellation_mutex);
            active_request_ids.insert(request["id"].get<uint64_t>());
        }

        try {
            std::thread([this, request]() mutable {
                json response;
                bool keep_running = true;
                try {
                    keep_running = dispatch(request, response);
                } catch (const std::exception & e) {
                    response = ipc_error("worker_exception", e.what());
                    if (request.contains("id")) {
                        response["id"] = request["id"];
                    }
                } catch (...) {
                    response = ipc_error("worker_exception", "Unknown worker dispatcher exception.");
                    if (request.contains("id")) {
                        response["id"] = request["id"];
                    }
                }
                if (!response.is_null() && !write_frame(response)) {
                    stopping.store(true);
                    if (fd >= 0) {
                        shutdown(fd, SHUT_RDWR);
                    }
                }
                if (!keep_running) {
                    stopping.store(true);
                    if (fd >= 0) {
                        shutdown(fd, SHUT_RDWR);
                    }
                }
                if (request.contains("id") && valid_request_id(request["id"])) {
                    const uint64_t request_id = request["id"].get<uint64_t>();
                    std::lock_guard<std::mutex> lock(cancellation_mutex);
                    active_request_ids.erase(request_id);
                    cancelled_request_ids.erase(request_id);
                }
                {
                    std::lock_guard<std::mutex> lock(active_mutex);
                    GGML_ASSERT(active_requests > 0);
                    --active_requests;
                }
                active_condition.notify_all();
            }).detach();
        } catch (const std::exception & e) {
            json response = ipc_error("dispatch_failed", e.what());
            if (request.contains("id")) {
                response["id"] = request["id"];
            }
            if (request.contains("id") && valid_request_id(request["id"])) {
                const uint64_t request_id = request["id"].get<uint64_t>();
                std::lock_guard<std::mutex> lock(cancellation_mutex);
                active_request_ids.erase(request_id);
                cancelled_request_ids.erase(request_id);
            }
            write_frame(response);
            {
                std::lock_guard<std::mutex> lock(active_mutex);
                GGML_ASSERT(active_requests > 0);
                --active_requests;
            }
            active_condition.notify_all();
        }
    }
#endif
    stopping.store(true);
    turn_condition.notify_all();
    context_condition.notify_all();
#ifndef _WIN32
    if (cancel_fd >= 0) {
        shutdown(cancel_fd, SHUT_RDWR);
    }
#endif
    if (ready_announced.load()) {
        ctx_server.terminate();
    }
#ifndef _WIN32
    // Keep this context alive until every detached dispatcher has released
    // its route/queue references. terminate() wakes any response readers.
    std::unique_lock<std::mutex> lock(active_mutex);
    active_condition.wait(lock, [this]() { return active_requests == 0; });
#endif
}

#include "server-context.h"
#include "server-ipc.h"
#include "server-ipc-events.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <poll.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <sys/socket.h>
#include <sys/types.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>

namespace {

using clock_type = std::chrono::steady_clock;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool wait_readable(int fd, int timeout_ms) {
    pollfd descriptor = {};
    descriptor.fd = fd;
    descriptor.events = POLLIN | POLLHUP | POLLERR;
    const int result = poll(&descriptor, 1, timeout_ms);
    return result > 0 && (descriptor.revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL));
}

void send_exact(int fd, const void * data, size_t size) {
    const auto * bytes = static_cast<const uint8_t *>(data);
    size_t offset = 0;
    while (offset < size) {
        const ssize_t count = send(fd, bytes + offset, size - offset, 0);
        if (count < 0 && errno == EINTR) {
            continue;
        }
        require(count > 0, "socket write failed");
        offset += static_cast<size_t>(count);
    }
}

bool recv_exact(int fd, void * data, size_t size, clock_type::time_point deadline) {
    auto * bytes = static_cast<uint8_t *>(data);
    size_t offset = 0;
    while (offset < size) {
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - clock_type::now()).count();
        if (remaining <= 0 || !wait_readable(fd, static_cast<int>(remaining))) {
            return false;
        }
        const ssize_t count = recv(fd, bytes + offset, size - offset, 0);
        if (count < 0 && errno == EINTR) {
            continue;
        }
        if (count <= 0) {
            return false;
        }
        offset += static_cast<size_t>(count);
    }
    return true;
}

void send_frame(int fd, const json & message) {
    const std::string body = message.dump();
    require(!body.empty() && body.size() <= 32 * 1024 * 1024, "invalid test IPC frame size");
    const uint32_t size = static_cast<uint32_t>(body.size());
    const uint8_t header[4] = {
        static_cast<uint8_t>((size >> 24) & 0xff),
        static_cast<uint8_t>((size >> 16) & 0xff),
        static_cast<uint8_t>((size >> 8) & 0xff),
        static_cast<uint8_t>(size & 0xff),
    };
    send_exact(fd, header, sizeof(header));
    send_exact(fd, body.data(), body.size());
}

json read_frame(int fd) {
    const auto deadline = clock_type::now() + std::chrono::seconds(5);
    uint8_t header[4] = {};
    require(recv_exact(fd, header, sizeof(header), deadline), "timed out reading IPC frame header");
    const uint32_t size =
        (static_cast<uint32_t>(header[0]) << 24) |
        (static_cast<uint32_t>(header[1]) << 16) |
        (static_cast<uint32_t>(header[2]) << 8) |
        static_cast<uint32_t>(header[3]);
    require(size > 0 && size <= 32 * 1024 * 1024, "invalid IPC response frame size");
    std::string body(size, '\0');
    require(recv_exact(fd, body.data(), body.size(), deadline), "timed out reading IPC frame body");
    return json::parse(body);
}

void send_cancel(int fd, uint64_t request_id) {
    uint8_t encoded[8] = {};
    for (int i = 7; i >= 0; --i) {
        encoded[i] = static_cast<uint8_t>(request_id & 0xff);
        request_id >>= 8;
    }
    send_exact(fd, encoded, sizeof(encoded));
}

struct request_state {
    bool handler_started = false;
    bool stream_started = false;
    bool released = false;
    bool completed = false;
};

struct shared_state {
    std::mutex mutex;
    std::condition_variable condition;
    std::unordered_map<uint64_t, std::shared_ptr<request_state>> requests;

    std::shared_ptr<request_state> get(uint64_t id) {
        std::lock_guard<std::mutex> lock(mutex);
        auto & state = requests[id];
        if (!state) {
            state = std::make_shared<request_state>();
        }
        return state;
    }

    bool wait_for(uint64_t id, bool request_stream, std::chrono::milliseconds timeout = std::chrono::seconds(5)) {
        const auto state = get(id);
        std::unique_lock<std::mutex> lock(mutex);
        return condition.wait_for(lock, timeout, [&]() {
            return request_stream ? state->stream_started : state->handler_started;
        });
    }

    void release(uint64_t id) {
        const auto state = get(id);
        {
            std::lock_guard<std::mutex> lock(mutex);
            state->released = true;
        }
        condition.notify_all();
    }

    bool is_released(uint64_t id) {
        const auto state = get(id);
        std::lock_guard<std::mutex> lock(mutex);
        return state->released;
    }

    void mark_completed(uint64_t id) {
        const auto state = get(id);
        {
            std::lock_guard<std::mutex> lock(mutex);
            state->completed = true;
        }
        condition.notify_all();
    }

    bool is_completed(uint64_t id) {
        const auto state = get(id);
        std::lock_guard<std::mutex> lock(mutex);
        return state->completed;
    }
};

class tracked_response : public server_http_res {
public:
    std::function<void()> completed;
    void on_complete() override {
        if (completed) completed();
    }
};

class ipc_fixture {
public:
    common_params params;
    server_context server;
    server_routes routes;
    int control[2] = {-1, -1};
    int cancel[2] = {-1, -1};
    std::shared_ptr<shared_state> state = std::make_shared<shared_state>();
    std::unique_ptr<server_ipc_context> ipc;
    std::unordered_map<uint64_t, json> received_responses;

    ipc_fixture() : routes(params, server) {
        routes.post_chat_completions = [shared = state](const server_http_req & req) {
            const json payload = json::parse(req.body);
            const uint64_t id = payload.at("test_id").get<uint64_t>();
            const auto request = shared->get(id);
            {
                std::lock_guard<std::mutex> lock(shared->mutex);
                request->handler_started = true;
            }
            shared->condition.notify_all();

            auto response = std::make_unique<tracked_response>();
            const std::function<bool()> should_stop = req.should_stop;
            response->next = [shared, request, should_stop, id, emitted = false](std::string & chunk) mutable {
                if (emitted) {
                    return false;
                }
                {
                    std::lock_guard<std::mutex> lock(shared->mutex);
                    request->stream_started = true;
                }
                shared->condition.notify_all();

                while (!should_stop() && !shared->is_released(id)) {
                    std::unique_lock<std::mutex> lock(shared->mutex);
                    shared->condition.wait_for(lock, std::chrono::milliseconds(2));
                }
                if (should_stop()) {
                    return false;
                }
                emitted = true;
                chunk = "test-chunk";
                return true;
            };
            response->completed = [shared, id]() { shared->mark_completed(id); };
            return response;
        };

        require(socketpair(AF_UNIX, SOCK_STREAM, 0, control) == 0, "failed to create control socketpair");
        require(socketpair(AF_UNIX, SOCK_STREAM, 0, cancel) == 0, "failed to create cancellation socketpair");
        ipc = std::make_unique<server_ipc_context>(control[1], cancel[1], routes, server);
        require(ipc->start(), "failed to start private IPC context");
    }

    ~ipc_fixture() {
        if (ipc) {
            ipc->stop();
            ipc->join();
            // join() closes the server-side descriptors owned by the IPC context.
            control[1] = -1;
            cancel[1] = -1;
        }
        if (control[0] >= 0) close(control[0]);
        if (control[1] >= 0) close(control[1]);
        if (cancel[0] >= 0) close(cancel[0]);
        if (cancel[1] >= 0) close(cancel[1]);
    }

    void submit(uint64_t id) {
        send_frame(control[0], {
            {"version", 1},
            {"id", id},
            {"command", "chat_completion"},
            {"payload", {{"stream", true}, {"test_id", id}}},
        });
    }

    json response_for(uint64_t id) {
        const auto existing = received_responses.find(id);
        if (existing != received_responses.end()) {
            json response = std::move(existing->second);
            received_responses.erase(existing);
            return response;
        }
        for (;;) {
            json frame = read_frame(control[0]);
            if (frame.contains("event")) {
                continue;
            }
            const uint64_t response_id = frame.value("id", uint64_t(0));
            if (response_id == id) {
                return frame;
            }
            received_responses.emplace(response_id, std::move(frame));
        }
    }

    void shutdown_worker(uint64_t id) {
        send_frame(control[0], {{"version", 1}, {"id", id}, {"command", "shutdown"}});
        const json response = response_for(id);
        require(response.value("ok", false), "shutdown command did not succeed");
        ipc->join();
    }
};

void test_parallel_cancellation_is_request_scoped() {
    ipc_fixture fixture;

    fixture.submit(1);
    fixture.submit(2);
    fixture.submit(3);
    for (uint64_t id : {1, 2, 3}) {
        require(fixture.state->wait_for(id, false), "request handler did not start concurrently");
        require(fixture.state->wait_for(id, true), "request stream did not start concurrently");
    }

    // Send both cancellation IDs on the independent control socket while a
    // third stream remains active. Neither cancellation may affect request 3.
    send_cancel(fixture.cancel[0], 1);
    send_cancel(fixture.cancel[0], 2);

    const json cancelled_one = fixture.response_for(1);
    const json cancelled_two = fixture.response_for(2);
    require(!cancelled_one.value("ok", true)
            && cancelled_one.at("error").at("code") == "cancelled",
            "request 1 did not receive its cancellation result");
    require(!cancelled_two.value("ok", true)
            && cancelled_two.at("error").at("code") == "cancelled",
            "request 2 did not receive its cancellation result");

    fixture.state->release(3);
    const json completed_three = fixture.response_for(3);
    require(completed_three.value("ok", false), "unrelated request 3 was interrupted");
    require(fixture.state->is_completed(1), "cancelled request 1 did not complete cleanup");
    require(fixture.state->is_completed(2), "cancelled request 2 did not complete cleanup");
    require(fixture.state->is_completed(3), "request 3 did not complete cleanup");

    fixture.shutdown_worker(4);
}

void test_cancellation_before_dispatch_is_retained() {
    ipc_fixture fixture;

    // Keep a live request so its cancellation response acts as an ordering
    // barrier for the independent cancellation-reader thread.
    fixture.submit(20);
    require(fixture.state->wait_for(20, true), "barrier request did not enter its stream");

    // Cancellation frames share one ordered socket. Seeing request 21 cancel
    // proves the reader consumed the preceding cancellation for not-yet-
    // dispatched request 22 as well.
    send_cancel(fixture.cancel[0], 22);
    send_cancel(fixture.cancel[0], 21);
    fixture.submit(21);
    require(fixture.state->wait_for(21, true), "barrier cancellation request did not enter its stream");

    const json barrier_response = fixture.response_for(21);
    require(!barrier_response.value("ok", true)
            && barrier_response.at("error").at("code") == "cancelled",
            "barrier request was not cancelled");

    // Request 22 is submitted only after the cancellation reader has consumed
    // its cancellation frame. Its handler must observe should_stop immediately.
    fixture.submit(22);
    require(fixture.state->wait_for(22, true), "pre-cancelled request did not enter its stream");
    const json pre_cancelled = fixture.response_for(22);
    require(!pre_cancelled.value("ok", true)
            && pre_cancelled.at("error").at("code") == "cancelled",
            "cancellation received before dispatch was not retained");

    fixture.state->release(20);
    const json remaining = fixture.response_for(20);
    require(remaining.value("ok", false), "unrelated barrier request was interrupted");
    fixture.shutdown_worker(23);
}

void test_shutdown_drains_active_dispatchers() {
    ipc_fixture fixture;
    fixture.submit(7);
    require(fixture.state->wait_for(7, true), "active request did not enter its stream");

    fixture.shutdown_worker(8);
    require(fixture.state->is_completed(7), "shutdown returned before active request cleanup");
}

void test_client_disconnect_stops_active_dispatchers() {
    ipc_fixture fixture;
    fixture.submit(9);
    require(fixture.state->wait_for(9, true), "active request did not enter its stream");

    close(fixture.control[0]);
    fixture.control[0] = -1;
    fixture.ipc->join();
    require(fixture.state->is_completed(9), "client disconnect did not release active dispatcher");
}

void test_tool_results_are_correlated_and_batch_waits_for_all() {
    ipc_fixture fixture;
    std::string error;
    require(fixture.ipc->begin_turn("turn-batch", 101, error), error);
    require(fixture.ipc->register_tool_calls("turn-batch", {"call-a", "call-b"}, error), error);

    std::mutex result_mutex;
    std::condition_variable result_condition;
    bool wait_completed = false;
    bool wait_succeeded = false;
    std::vector<json> results;
    std::thread waiter([&]() {
        std::string wait_error;
        const bool ok = fixture.ipc->wait_for_tool_results(
            "turn-batch", {"call-a", "call-b"}, results, wait_error);
        {
            std::lock_guard<std::mutex> lock(result_mutex);
            wait_succeeded = ok;
            wait_completed = true;
        }
        result_condition.notify_all();
    });

    send_frame(fixture.control[0], {
        {"version", 1}, {"id", 31}, {"command", "tool_result"},
        {"payload", {{"turn_id", "turn-batch"}, {"tool_call_id", "call-b"},
                     {"status", "failed"}, {"content", "second failed"}}},
    });
    require(fixture.response_for(31).value("ok", false), "second Tool result was not accepted");
    {
        std::lock_guard<std::mutex> lock(result_mutex);
        require(!wait_completed, "turn resumed before every Tool call in the batch had a result");
    }

    send_frame(fixture.control[0], {
        {"version", 1}, {"id", 32}, {"command", "tool_result"},
        {"payload", {{"turn_id", "turn-batch"}, {"tool_call_id", "call-a"},
                     {"status", "completed"}, {"content", "first completed"}}},
    });
    require(fixture.response_for(32).value("ok", false), "first Tool result was not accepted");
    {
        std::unique_lock<std::mutex> lock(result_mutex);
        require(result_condition.wait_for(lock, std::chrono::seconds(5), [&]() { return wait_completed; }),
                "turn did not wake after all Tool results arrived");
    }
    waiter.join();
    require(wait_succeeded, "turn wait failed after all Tool results arrived");
    require(results.size() == 2, "turn did not receive both Tool results");
    require(results[0].at("tool_call_id") == "call-a"
            && results[0].at("status") == "completed"
            && results[1].at("tool_call_id") == "call-b"
            && results[1].at("status") == "failed",
            "Tool results were not returned in the registered call order");
    fixture.ipc->end_turn("turn-batch");
    fixture.shutdown_worker(33);
}

void test_tool_result_rejects_unknown_and_duplicate_calls() {
    ipc_fixture fixture;
    std::string error;
    require(fixture.ipc->begin_turn("turn-validation", 111, error), error);
    require(fixture.ipc->register_tool_calls("turn-validation", {"known-call"}, error), error);

    send_frame(fixture.control[0], {
        {"version", 1}, {"id", 41}, {"command", "tool_result"},
        {"payload", {{"turn_id", "turn-validation"}, {"tool_call_id", "unknown-call"},
                     {"status", "completed"}, {"content", "ignored"}}},
    });
    const json unknown = fixture.response_for(41);
    require(!unknown.value("ok", true) && unknown.at("error").at("code") == "unknown_tool_call",
            "unknown Tool call result was not rejected");

    const json payload = {
        {"turn_id", "turn-validation"}, {"tool_call_id", "known-call"},
        {"status", "denied"}, {"content", "user denied"},
    };
    send_frame(fixture.control[0], {{"version", 1}, {"id", 42}, {"command", "tool_result"}, {"payload", payload}});
    require(fixture.response_for(42).value("ok", false), "valid denial result was not accepted");

    send_frame(fixture.control[0], {{"version", 1}, {"id", 43}, {"command", "tool_result"}, {"payload", payload}});
    const json duplicate = fixture.response_for(43);
    require(!duplicate.value("ok", true) && duplicate.at("error").at("code") == "duplicate_tool_result",
            "duplicate Tool result was not rejected");

    std::vector<json> results;
    require(fixture.ipc->wait_for_tool_results("turn-validation", {"known-call"}, results, error), error);
    require(results.size() == 1 && results[0].at("status") == "denied",
            "denial result was not retained for the pending turn");
    fixture.ipc->end_turn("turn-validation");
    fixture.shutdown_worker(44);
}

void test_turn_wait_wakes_on_cancellation() {
    ipc_fixture fixture;
    std::string error;
    require(fixture.ipc->begin_turn("turn-cancel", 77, error), error);
    require(fixture.ipc->register_tool_calls("turn-cancel", {"call-cancel"}, error), error);

    std::mutex result_mutex;
    std::condition_variable result_condition;
    bool wait_completed = false;
    bool wait_succeeded = true;
    std::thread waiter([&]() {
        std::vector<json> results;
        std::string wait_error;
        const bool ok = fixture.ipc->wait_for_tool_results("turn-cancel", {"call-cancel"}, results, wait_error);
        {
            std::lock_guard<std::mutex> lock(result_mutex);
            wait_succeeded = ok;
            wait_completed = true;
        }
        result_condition.notify_all();
    });

    send_cancel(fixture.cancel[0], 77);
    {
        std::unique_lock<std::mutex> lock(result_mutex);
        require(result_condition.wait_for(lock, std::chrono::seconds(5), [&]() { return wait_completed; }),
                "cancellation did not wake the pending Tool-result wait");
    }
    waiter.join();
    require(!wait_succeeded, "cancelled logical turn incorrectly resumed");
    fixture.ipc->end_turn("turn-cancel");
    fixture.shutdown_worker(78);
}

void test_shutdown_wakes_turn_wait() {
    ipc_fixture fixture;
    std::string error;
    require(fixture.ipc->begin_turn("turn-shutdown", 88, error), error);
    require(fixture.ipc->register_tool_calls("turn-shutdown", {"call-shutdown"}, error), error);

    std::mutex result_mutex;
    std::condition_variable result_condition;
    bool wait_completed = false;
    bool wait_succeeded = true;
    std::thread waiter([&]() {
        std::vector<json> results;
        std::string wait_error;
        const bool ok = fixture.ipc->wait_for_tool_results("turn-shutdown", {"call-shutdown"}, results, wait_error);
        {
            std::lock_guard<std::mutex> lock(result_mutex);
            wait_succeeded = ok;
            wait_completed = true;
        }
        result_condition.notify_all();
    });

    fixture.shutdown_worker(89);
    {
        std::unique_lock<std::mutex> lock(result_mutex);
        require(result_condition.wait_for(lock, std::chrono::seconds(5), [&]() { return wait_completed; }),
                "Worker shutdown did not wake the pending Tool-result wait");
    }
    waiter.join();
    require(!wait_succeeded, "shutdown-interrupted logical turn incorrectly resumed");
}



void test_model_turn_streams_final_text_and_one_terminal_response() {
    ipc_fixture fixture;
    fixture.routes.post_chat_completions = [](const server_http_req & req) {
        const json payload = json::parse(req.body);
        require(payload.at("stream") == true, "model_turn did not request streaming inference");
        require(payload.at("messages").is_array(), "model_turn did not forward conversation messages");
        auto response = std::make_unique<tracked_response>();
        auto chunks = std::make_shared<std::vector<std::string>>(std::vector<std::string>{
            R"(data: {"choices":[{"delta":{"content":"Hello"},"finish_reason":null}]})" "\n\n",
            R"(data: {"choices":[{"delta":{},"finish_reason":"stop"}]})" "\n\n",
            "data: [DONE]\n\n",
        });
        response->next = [chunks, index = size_t(0)](std::string & chunk) mutable {
            if (index >= chunks->size()) return false;
            chunk = (*chunks)[index++];
            return index < chunks->size();
        };
        return response;
    };

    send_frame(fixture.control[0], {
        {"version", 1}, {"id", 90}, {"command", "model_turn"},
        {"payload", {
            {"turn_id", "turn-text"},
            {"messages", json::array({{{"role", "user"}, {"content", "Say hello"}}})},
            {"tools", json::array()},
            {"generation", {{"temperature", 0.2}}},
        }},
    });

    std::vector<json> events;
    json terminal;
    for (;;) {
        json frame = read_frame(fixture.control[0]);
        if (frame.value("id", uint64_t(0)) != 90) continue;
        if (frame.value("event", "") == "turn_event") {
            events.push_back(frame.at("data"));
        } else if (frame.contains("ok")) {
            terminal = std::move(frame);
            break;
        }
    }
    require(terminal.value("ok", false), "text-only model_turn did not complete successfully");
    require(terminal.at("result").at("turn_id") == "turn-text", "terminal response lost the logical turn ID");
    require(terminal.at("result").at("message").at("content") == "Hello",
            "terminal response did not contain the final assistant text");
    require(events.size() == 2, "model_turn did not emit inference status and text delta events");
    require(events[0].at("type") == "status" && events[0].at("status") == "inference",
            "model_turn did not announce inference status");
    require(events[1].at("type") == "text_delta" && events[1].at("text") == "Hello",
            "model_turn text delta was not relayed");
    fixture.shutdown_worker(91);
}

json context_source_test_snapshot();

void test_model_turn_waits_for_tool_result_then_continues() {
    ipc_fixture fixture;
    auto round = std::make_shared<int>(0);
    const json source_snapshot = context_source_test_snapshot();
    const json initial_provenance = json::array({
        {
            {"kind", "canonical_history"},
            {"message_id", source_snapshot["messages"][0]["message_id"]},
            {"position", 0},
            {"selection_kind", "current_user"},
            {"source_fingerprint", source_snapshot["messages"][0]["fingerprint"]},
            {"client_message_id", "client-current"},
            {"role", "user"},
        },
    });
    fixture.routes.post_chat_completions = [round, &fixture, source_snapshot](const server_http_req & req) -> server_http_res_ptr {
        const json payload = json::parse(req.body);
        const int current_round = (*round)++;
        if (req.context_stage) {
            json decision;
            std::string validation_error;
            require(req.context_stage->validate({
                {"server_token_count", 17},
                {"model_position_count", 19},
                {"slot_context_capacity", 4096},
                {"output_token_limit", 512},
                {"modality", "multimodal"},
                {"mtmd_used", true},
                {"media_position_count", nullptr},
            }, decision, validation_error), validation_error);
            if (current_round == 1 || current_round == 2) {
                require(decision.value("decision", "") == "revise",
                        "Tool continuation did not receive the requested candidate revision");
                return server_http_res_ptr();
            }
            require(decision.value("decision", "") == "accept",
                    "managed model-turn route did not receive the accepted Context validation decision");
        }
        std::string pinned_conversation;
        json pinned_source;
        std::string source_error;
        require(fixture.ipc->get_turn_context_source(
                    "turn-tool", pinned_conversation, pinned_source, source_error), source_error);
        require(pinned_conversation == "conversation-tool",
                "logical Tool continuation lost its pinned conversation identity");
        require(pinned_source == source_snapshot,
                "logical Tool continuation changed its pinned canonical source snapshot");
        if (current_round == 0) {
            pinned_source["messages"][0]["fingerprint"] = std::string(64, 'b');
        }
        auto response = std::make_unique<tracked_response>();
        auto chunks = std::make_shared<std::vector<std::string>>();
        if (current_round == 0) {
            require(payload.at("messages").size() == 1, "first model-turn round received unexpected messages");
            const json tool_delta = json::parse(
                R"json({"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"lookup","arguments":"{\"q\":\"x\"}"}}]},"finish_reason":"tool_calls"}]})json");
            chunks->push_back("data: " + tool_delta.dump() + "\n\n");
        } else {
            require(payload.at("messages").size() == 3, "continued model-turn did not append assistant Tool call and Tool result messages");
            require(payload.at("messages")[1].at("role") == "assistant"
                    && payload.at("messages")[1].at("tool_calls")[0].at("id") == "call-1",
                    "continued model-turn did not append the assistant Tool-call message");
            require(payload.at("messages")[2].at("role") == "tool"
                    && payload.at("messages")[2].at("tool_call_id") == "call-1"
                    && payload.at("messages")[2].at("content") == "Refreshed Tool result summary.",
                    "continued model-turn did not retain the correlated derived Tool-result summary");
            chunks->push_back(
                R"(data: {"choices":[{"delta":{"content":"The result is ready."},"finish_reason":null}]})" "\n\n");
            chunks->push_back(
                R"(data: {"choices":[{"delta":{},"finish_reason":"stop"}]})" "\n\n");
        }
        chunks->push_back("data: [DONE]\n\n");
        response->next = [chunks, index = size_t(0)](std::string & chunk) mutable {
            if (index >= chunks->size()) return false;
            chunk = (*chunks)[index++];
            return index < chunks->size();
        };
        return response;
    };

    send_frame(fixture.control[0], {
        {"version", 1}, {"id", 100}, {"command", "model_turn"},
        {"payload", {
            {"turn_id", "turn-tool"},
            {"messages", json::array({{{"role", "user"}, {"content", "Use lookup"}}})},
            {"tools", json::array({{{"type", "function"}, {"function", {{"name", "lookup"}}}}})},
            {"generation", json::object()},
            {"conversation_id", "conversation-tool"},
            {"context_source", source_snapshot},
            {"context_provenance", initial_provenance},
        }},
    });

    std::vector<json> events;
    json terminal;
    json tool_stage_candidate;
    json tool_stage_provenance;
    bool sent_result = false;
    for (;;) {
        json frame = read_frame(fixture.control[0]);
        const uint64_t id = frame.value("id", uint64_t(0));
        if (id == 100 && frame.value("event", "") == "turn_event") {
            const json data = frame.at("data");
            events.push_back(data);
            if (data.value("type", "") == "context_prepare") {
                const uint64_t stage_sequence = data.at("stage_sequence").get<uint64_t>();
                require(data.at("candidate_revision") == 0,
                        "initial and Tool-resumed preparation must start at candidate revision zero");
                require(data.at("source_manifest") == source_snapshot,
                        "Context preparation did not expose the pinned canonical source snapshot");
                require(data.at("conversation_id") == "conversation-tool",
                        "Context preparation lost the pinned conversation identity");
                require(data.at("dependencies").at("items") == source_snapshot["dependencies"],
                        "Context preparation did not expose the source dependencies");
                require(data.at("messages").size() == data.at("provenance").size(),
                        "Context preparation messages and provenance are not aligned");
                if (stage_sequence == 1) {
                    require(data.at("stage_id") == "turn-tool:stage:1",
                            "initial Context stage identity was not native-generated as expected");
                    require(data.at("messages").size() == 1
                            && data.at("provenance") == initial_provenance,
                            "initial Context preparation changed the candidate or provenance");
                } else if (stage_sequence == 2) {
                    tool_stage_candidate = data["messages"];
                    tool_stage_provenance = data["provenance"];
                    require(data.at("stage_id") == "turn-tool:stage:2",
                            "Tool continuation did not receive a new Context stage identity");
                    require(data.at("messages").size() == 3
                            && data.at("provenance").size() == 3,
                            "Tool continuation Context preparation lost active-turn messages or provenance");
                    require(data.at("provenance")[1].at("kind") == "active_turn_addition"
                            && data.at("provenance")[1].at("origin") == "native_tool_call"
                            && data.at("provenance")[1].at("turn_id") == "turn-tool"
                            && data.at("provenance")[1].at("tool_call_ids")[0] == "call-1",
                            "native Tool-call addition was not represented with its logical-turn identity");
                    require(data.at("provenance")[2].at("kind") == "active_turn_addition"
                            && data.at("provenance")[2].at("origin") == "native_tool_result"
                            && data.at("provenance")[2].at("turn_id") == "turn-tool"
                            && data.at("provenance")[2].at("status") == "completed"
                            && data.at("provenance")[2].at("tool_call_ids")[0] == "call-1",
                            "native Tool result was not represented with its call identity and explicit status");
                    tool_stage_candidate[2]["content"] = "Completed Tool result summary.";
                    tool_stage_provenance[2]["origin"] = "native_tool_result_summary";
                    tool_stage_provenance[2]["tool_name"] = "lookup";
                    tool_stage_provenance[2]["source_sha256"] = std::string(64, 'a');
                    tool_stage_provenance[2]["summary_request_id"] = std::string(32, 'b');
                } else {
                    throw std::runtime_error("unexpected Context stage sequence");
                }
                const uint64_t reply_id = 102 + stage_sequence;
                send_frame(fixture.control[0], {
                    {"version", 1}, {"id", reply_id}, {"command", "context_prepared"},
                    {"payload", {
                        {"model_turn_request_id", 100},
                        {"turn_id", "turn-tool"},
                        {"stage_id", data["stage_id"]},
                        {"stage_sequence", stage_sequence},
                        {"candidate_revision", 0},
                        {"outcome", "ready"},
                        {"messages", data["messages"]},
                        {"provenance", data["provenance"]},
                    }},
                });
            } else if (data.value("type", "") == "context_validate") {
                const uint64_t stage_sequence = data.at("stage_sequence").get<uint64_t>();
                require(data.at("stage_id") == "turn-tool:stage:" + std::to_string(stage_sequence),
                        "Context validation event changed the stage identity");
                const uint64_t candidate_revision = data.at("candidate_revision").get<uint64_t>();
                require(candidate_revision <= 2,
                        "Tool continuation candidate revision advanced more than twice");
                require(data.at("server_token_count") == 17
                        && data.at("model_position_count") == 19
                        && data.at("slot_context_capacity") == 4096
                        && data.at("output_token_limit") == 512
                        && data.at("modality") == "multimodal"
                        && data.at("mtmd_used") == true
                        && data.at("media_position_count").is_null(),
                        "Context validation event did not preserve the distinct native measurement fields");
                const uint64_t reply_id = 105 + stage_sequence + candidate_revision;
                json decision_payload = {
                    {"model_turn_request_id", 100},
                    {"turn_id", "turn-tool"},
                    {"stage_id", data["stage_id"]},
                    {"stage_sequence", stage_sequence},
                    {"candidate_revision", candidate_revision},
                };
                if (stage_sequence == 2 && candidate_revision < 2) {
                    decision_payload["decision"] = "revise";
                    // context_validate carries measurements only. The revision
                    // candidate is the structured snapshot captured at prepare.
                    if (candidate_revision == 1) {
                        tool_stage_candidate[2]["content"] = "Refreshed Tool result summary.";
                        tool_stage_provenance[2]["summary_request_id"] = std::string(32, 'c');
                    }
                    decision_payload["messages"] = tool_stage_candidate;
                    decision_payload["provenance"] = tool_stage_provenance;
                } else {
                    decision_payload["decision"] = "accept";
                }
                send_frame(fixture.control[0], {
                    {"version", 1}, {"id", reply_id}, {"command", "context_decision"},
                    {"payload", std::move(decision_payload)},
                });
            } else if (data.value("type", "") == "tool_call" && !sent_result) {
                require(data.at("tool_call_id") == "call-1", "Worker emitted the wrong Tool-call ID");
                require(data.at("name") == "lookup" && data.at("arguments").at("q") == "x",
                        "Worker emitted malformed Tool-call details");
                send_frame(fixture.control[0], {
                    {"version", 1}, {"id", 101}, {"command", "tool_result"},
                    {"payload", {
                        {"turn_id", "turn-tool"}, {"tool_call_id", "call-1"},
                        {"status", "completed"}, {"content", "lookup result"},
                    }},
                });
                sent_result = true;
            }
        } else if ((id == 103 || id == 104 || id == 106 || id == 107 || id == 108 || id == 109) && frame.contains("ok")) {
            require(frame.value("ok", false)
                    && frame.at("result").value("accepted", false)
                    && frame.at("result").value("model_turn_request_id", uint64_t(0)) == 100,
                    "native Context reply was not correlated and acknowledged");
        } else if (id == 100 && frame.contains("ok")) {
            terminal = std::move(frame);
            break;
        }
    }
    require(sent_result, "Worker did not emit a Tool-call event");
    require(terminal.value("ok", false), "Worker-owned Tool continuation did not complete");
    require(terminal.at("result").at("message").at("content") == "The result is ready.",
            "Worker did not return the model's post-Tool final answer");
    require(std::count_if(events.begin(), events.end(), [](const json & event) {
        return event.value("type", "") == "context_prepare";
    }) == 2, "initial and Tool-resumed stages did not each prepare exactly once");
    require(std::count_if(events.begin(), events.end(), [](const json & event) {
        return event.value("type", "") == "context_validate";
    }) == 4, "initial and Tool-resumed candidates did not each validate in stage/revision order");
    require(*round == 4, "Worker did not rebuild the Tool continuation for both summary revisions");
    std::string released_conversation;
    json released_source;
    std::string released_error;
    require(!fixture.ipc->get_turn_context_source(
                "turn-tool", released_conversation, released_source, released_error),
            "completed logical turn retained its pinned source snapshot");
    require(std::any_of(events.begin(), events.end(), [](const json & event) {
        return event.value("type", "") == "status"
            && event.value("status", "") == "waiting_for_tool_results";
    }), "Worker did not report that it was waiting for Tool results");
    fixture.shutdown_worker(102);
}

void test_context_revision_rebuilds_route_and_rejects_stale_reply() {
    ipc_fixture fixture;
    json source_snapshot = context_source_test_snapshot();
    source_snapshot["messages"] = json::array({
        {
            {"message_id", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
            {"position", 0},
            {"role", "assistant"},
            {"selection_kind", "eligible_historical_turn_member"},
            {"fingerprint", std::string(64, 'e')},
            {"turn_outcome", "completed"},
        },
        source_snapshot["messages"][0],
    });
    // The prepended historical source row shifts the current user's canonical
    // position; keep the source manifest and candidate provenance aligned.
    source_snapshot["messages"][1]["position"] = 1;

    const json instruction = {{"role", "system"}, {"content", "Keep the answer concise."}};
    const json historical = {{"role", "assistant"}, {"content", "An old exchange."}};
    const json current_user = {
        {"role", "user"},
        {"content", json::array({
            {{"type", "text"}, {"text", "What is in this picture?"}},
            {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,AA=="}}}},
        })},
    };
    const json initial_messages = json::array({instruction, historical, current_user});
    const json initial_provenance = json::array({
        {
            {"kind", "request_instruction"},
            {"instruction_index", 0},
            {"role", "system"},
        },
        {
            {"kind", "canonical_history"},
            {"message_id", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
            {"position", 0},
            {"selection_kind", "eligible_historical_turn_member"},
            {"source_fingerprint", std::string(64, 'e')},
            {"role", "assistant"},
        },
        {
            {"kind", "canonical_history"},
            {"message_id", source_snapshot["messages"][1]["message_id"]},
            {"position", 1},
            {"selection_kind", "current_user"},
            {"source_fingerprint", source_snapshot["messages"][1]["fingerprint"]},
            {"client_message_id", "client-current"},
            {"role", "user"},
        },
    });
    const json revised_messages = json::array({instruction, current_user});
    const json revised_provenance = json::array({
        initial_provenance[0],
        initial_provenance[2],
    });

    auto route_calls = std::make_shared<int>(0);
    auto observed_messages = std::make_shared<std::vector<json>>();
    fixture.routes.post_chat_completions = [route_calls, observed_messages](const server_http_req & req) -> server_http_res_ptr {
        const json body = json::parse(req.body);
        observed_messages->push_back(body.at("messages"));
        const int call = (*route_calls)++;
        require(req.context_stage != nullptr && req.context_stage->decision != nullptr,
                "managed route did not receive its request-scoped Context decision state");
        require(req.context_stage->stage_id == "turn-context-revision:stage:1"
                && req.context_stage->stage_sequence == 1
                && req.context_stage->candidate_revision == static_cast<uint64_t>(call),
                "revised route invocation changed stage identity or failed to advance candidate revision");

        json decision;
        std::string validation_error;
        require(req.context_stage->validate({
            {"server_token_count", 23},
            {"model_position_count", 23},
            {"slot_context_capacity", 4096},
            {"output_token_limit", 128},
            {"modality", "multimodal"},
            {"mtmd_used", true},
            {"media_position_count", nullptr},
        }, decision, validation_error), validation_error);
        if (decision.value("decision", "") == "revise") {
            return server_http_res_ptr();
        }
        require(decision.value("decision", "") == "accept",
                "revised candidate route did not receive an accept decision");
        auto response = std::make_unique<tracked_response>();
        auto chunks = std::make_shared<std::vector<std::string>>(std::vector<std::string>{
            R"(data: {"choices":[{"delta":{"content":"Candidate accepted."},"finish_reason":null}]})" "\n\n",
            R"(data: {"choices":[{"delta":{},"finish_reason":"stop"}]})" "\n\n",
            "data: [DONE]\n\n",
        });
        response->next = [chunks, index = size_t(0)](std::string & chunk) mutable {
            if (index >= chunks->size()) return false;
            chunk = (*chunks)[index++];
            return index < chunks->size();
        };
        return response;
    };

    send_frame(fixture.control[0], {
        {"version", 1}, {"id", 500}, {"command", "model_turn"},
        {"payload", {
            {"turn_id", "turn-context-revision"},
            {"messages", initial_messages},
            {"tools", json::array()},
            {"generation", json::object()},
            {"conversation_id", "conversation-revision"},
            {"context_source", source_snapshot},
            {"context_provenance", initial_provenance},
        }},
    });

    bool saw_prepare = false;
    bool saw_revision = false;
    bool saw_accept = false;
    json terminal;
    std::vector<json> events;
    for (;;) {
        const json frame = read_frame(fixture.control[0]);
        const uint64_t id = frame.value("id", uint64_t(0));
        if (id == 500 && frame.value("event", "") == "turn_event") {
            const json data = frame.at("data");
            events.push_back(data);
            if (data.value("type", "") == "context_prepare") {
                require(!saw_prepare, "a candidate revision unexpectedly emitted another context_prepare");
                require(data.at("stage_id") == "turn-context-revision:stage:1"
                        && data.at("stage_sequence") == 1
                        && data.at("candidate_revision") == 0,
                        "initial Context preparation used incorrect stage correlation");
                require(data.at("conversation_id") == "conversation-revision"
                        && data.at("source_manifest") == source_snapshot,
                        "initial Context preparation did not retain the pinned conversation/source identity");
                require(data.at("messages") == initial_messages
                        && data.at("provenance") == initial_provenance,
                        "initial Context preparation changed the structured candidate or provenance");
                require(data.at("instructions").at("messages") == json::array({instruction})
                        && data.at("request_config").at("tools") == json::array()
                        && data.at("request_config").at("generation") == json::object()
                        && data.at("dependencies").at("items") == source_snapshot["dependencies"],
                        "initial Context preparation did not preserve its instruction, request-config or dependency envelopes");
                send_frame(fixture.control[0], {
                    {"version", 1}, {"id", 501}, {"command", "context_prepared"},
                    {"payload", {
                        {"model_turn_request_id", 500},
                        {"turn_id", "turn-context-revision"},
                        {"stage_id", data["stage_id"]},
                        {"stage_sequence", 1},
                        {"candidate_revision", 0},
                        {"outcome", "ready"},
                        {"messages", initial_messages},
                        {"provenance", initial_provenance},
                    }},
                });
                saw_prepare = true;
            } else if (data.value("type", "") == "context_validate") {
                require(data.at("stage_id") == "turn-context-revision:stage:1"
                        && data.at("stage_sequence") == 1,
                        "Context revision changed the stage identity or sequence");
                const uint64_t revision = data.at("candidate_revision").get<uint64_t>();
                if (revision == 0) {
                    require(!saw_revision, "initial candidate was validated more than once");
                    send_frame(fixture.control[0], {
                        {"version", 1}, {"id", 502}, {"command", "context_decision"},
                        {"payload", {
                            {"model_turn_request_id", 500},
                            {"turn_id", "turn-context-revision"},
                            {"stage_id", data["stage_id"]},
                            {"stage_sequence", 1},
                            {"candidate_revision", 0},
                            {"decision", "revise"},
                            {"messages", revised_messages},
                            {"provenance", revised_provenance},
                            {"summary_source_manifest", trimmed_summary_source},
                        }},
                    });
                    saw_revision = true;
                } else if (revision == 1) {
                    require(saw_revision && !saw_accept,
                            "revised candidate validation arrived out of order");
                    send_frame(fixture.control[0], {
                        {"version", 1}, {"id", 503}, {"command", "context_decision"},
                        {"payload", {
                            {"model_turn_request_id", 500},
                            {"turn_id", "turn-context-revision"},
                            {"stage_id", data["stage_id"]},
                            {"stage_sequence", 1},
                            {"candidate_revision", 1},
                            {"decision", "accept"},
                        }},
                    });
                    saw_accept = true;
                } else {
                    throw std::runtime_error("Context candidate revision did not advance exactly once");
                }
            }
        } else if ((id == 501 || id == 502 || id == 503) && frame.contains("ok")) {
            require(frame.value("ok", false)
                    && frame.at("result").value("accepted", false),
                    "Context revision reply was not acknowledged");
            if (id == 502) {
                send_frame(fixture.control[0], {
                    {"version", 1}, {"id", 504}, {"command", "context_decision"},
                    {"payload", {
                        {"model_turn_request_id", 500},
                        {"turn_id", "turn-context-revision"},
                        {"stage_id", "turn-context-revision:stage:1"},
                        {"stage_sequence", 1},
                        {"candidate_revision", 0},
                        {"decision", "accept"},
                    }},
                });
            }
        } else if (id == 504 && frame.contains("ok")) {
            require(!frame.value("ok", true)
                    && frame.at("error").value("code", "") == "duplicate_context_reply",
                    "a stale reply for the rejected candidate was not rejected");
        } else if (id == 500 && frame.contains("ok")) {
            terminal = frame;
            break;
        }
    }

    if (!(saw_prepare && saw_revision && saw_accept)) {
        std::string observed;
        for (const auto & event : events) {
            if (!observed.empty()) observed += ", ";
            observed += event.value("type", std::string("unknown"));
            if (event.contains("stage_sequence")) {
                observed += "[stage=" + std::to_string(event["stage_sequence"].get<uint64_t>());
                if (event.contains("candidate_revision")) {
                    observed += ",revision=" + std::to_string(event["candidate_revision"].get<uint64_t>());
                }
                observed += "]";
            }
        }
        throw std::runtime_error(
            "Context revision lifecycle did not complete all expected exchanges "
            "(prepare=" + std::string(saw_prepare ? "true" : "false")
            + ", revise=" + (saw_revision ? "true" : "false")
            + ", accept=" + (saw_accept ? "true" : "false")
            + ", route_calls=" + std::to_string(*route_calls)
            + ", events=[" + observed + "])");
    }
    require(*route_calls == 2 && observed_messages->size() == 2,
            "a revised candidate did not re-enter the native chat route exactly once");
    require((*observed_messages)[0] == initial_messages,
            "initial route invocation did not receive the original structured candidate");
    require((*observed_messages)[1] == revised_messages,
            "revised route invocation did not receive the replacement structured candidate");
    require((*observed_messages)[1][0] == instruction
            && (*observed_messages)[1][1] == current_user,
            "revision did not preserve request instructions and multimodal current-user content");
    require(terminal.value("ok", false)
            && terminal.at("result").at("message").at("content") == "Candidate accepted.",
            "accepted revised candidate did not complete the logical turn");

    std::string released_conversation;
    json released_source;
    std::string released_error;
    require(!fixture.ipc->get_turn_context_source(
                "turn-context-revision", released_conversation, released_source, released_error),
            "completed revised logical turn retained its pinned source snapshot");
    fixture.shutdown_worker(505);
}

void test_context_fail_decision_terminates_and_releases_pinned_source() {
    ipc_fixture fixture;
    const json source_snapshot = context_source_test_snapshot();
    const json messages = json::array({{{"role", "user"}, {"content", "Do not submit this candidate."}}});
    const json provenance = json::array({
        {
            {"kind", "canonical_history"},
            {"message_id", source_snapshot["messages"][0]["message_id"]},
            {"position", 0},
            {"selection_kind", "current_user"},
            {"source_fingerprint", source_snapshot["messages"][0]["fingerprint"]},
            {"client_message_id", "client-current"},
            {"role", "user"},
        },
    });
    auto route_calls = std::make_shared<int>(0);
    fixture.routes.post_chat_completions = [route_calls](const server_http_req & req) {
        ++(*route_calls);
        json decision;
        std::string validation_error;
        require(req.context_stage->validate({
            {"server_token_count", 12},
            {"model_position_count", 12},
            {"slot_context_capacity", 4096},
            {"output_token_limit", 64},
            {"modality", "text"},
            {"mtmd_used", false},
            {"media_position_count", nullptr},
        }, decision, validation_error), validation_error);
        require(decision.value("decision", "") == "fail",
                "native route did not receive the terminal Context failure decision");
        return server_http_res_ptr();
    };

    send_frame(fixture.control[0], {
        {"version", 1}, {"id", 520}, {"command", "model_turn"},
        {"payload", {
            {"turn_id", "turn-context-fail"},
            {"messages", messages},
            {"tools", json::array()},
            {"generation", json::object()},
            {"conversation_id", "conversation-fail"},
            {"context_source", source_snapshot},
            {"context_provenance", provenance},
        }},
    });

    bool saw_prepare = false;
    bool saw_validate = false;
    json terminal;
    for (;;) {
        const json frame = read_frame(fixture.control[0]);
        const uint64_t id = frame.value("id", uint64_t(0));
        if (id == 520 && frame.value("event", "") == "turn_event") {
            const json data = frame.at("data");
            if (data.value("type", "") == "context_prepare") {
                saw_prepare = true;
                send_frame(fixture.control[0], {
                    {"version", 1}, {"id", 521}, {"command", "context_prepared"},
                    {"payload", {
                        {"model_turn_request_id", 520},
                        {"turn_id", "turn-context-fail"},
                        {"stage_id", data["stage_id"]},
                        {"stage_sequence", data["stage_sequence"]},
                        {"candidate_revision", 0},
                        {"outcome", "ready"},
                        {"messages", data["messages"]},
                        {"provenance", data["provenance"]},
                    }},
                });
            } else if (data.value("type", "") == "context_validate") {
                saw_validate = true;
                send_frame(fixture.control[0], {
                    {"version", 1}, {"id", 522}, {"command", "context_decision"},
                    {"payload", {
                        {"model_turn_request_id", 520},
                        {"turn_id", "turn-context-fail"},
                        {"stage_id", data["stage_id"]},
                        {"stage_sequence", data["stage_sequence"]},
                        {"candidate_revision", data["candidate_revision"]},
                        {"decision", "fail"},
                        {"error", {
                            {"code", "context_budget_exceeded"},
                            {"message", "The candidate exceeds the configured usable context budget."},
                            {"details", {
                                {"model_position_count", 4200},
                                {"usable_input_budget", 4000},
                                {"slot_context_capacity", 8192},
                                {"output_token_limit", 2048},
                                {"safety_margin_tokens", 410},
                                {"protected_recent_turns", 2},
                                {"compacted_turn_count", 3},
                            }},
                        }},
                    }},
                });
            }
        } else if ((id == 521 || id == 522) && frame.contains("ok")) {
            require(frame.value("ok", false)
                    && frame.at("result").value("accepted", false),
                    "terminal Context failure reply was not acknowledged");
        } else if (id == 520 && frame.contains("ok")) {
            terminal = frame;
            break;
        }
    }

    require(saw_prepare && saw_validate && *route_calls == 1,
            "terminal Context failure did not stop after the single gated route invocation");
    require(!terminal.value("ok", true)
            && terminal.at("error").value("code", "") == "context_budget_exceeded"
            && terminal.at("error").at("details") == json({
                {"model_position_count", 4200},
                {"usable_input_budget", 4000},
                {"slot_context_capacity", 8192},
                {"output_token_limit", 2048},
                {"safety_margin_tokens", 410},
                {"protected_recent_turns", 2},
                {"compacted_turn_count", 3},
            }),
            "native dispatcher did not preserve the typed Context failure and numeric diagnostics");
    std::string released_conversation;
    json released_source;
    std::string released_error;
    require(!fixture.ipc->get_turn_context_source(
                "turn-context-fail", released_conversation, released_source, released_error),
            "failed logical turn retained its pinned source snapshot");
    fixture.shutdown_worker(523);
}

void test_context_revision_rejects_modified_current_user_content() {
    ipc_fixture fixture;
    const json source_snapshot = context_source_test_snapshot();
    const json messages = json::array({{{"role", "user"}, {"content", "The original user content."}}});
    const json provenance = json::array({
        {
            {"kind", "canonical_history"},
            {"message_id", source_snapshot["messages"][0]["message_id"]},
            {"position", 0},
            {"selection_kind", "current_user"},
            {"source_fingerprint", source_snapshot["messages"][0]["fingerprint"]},
            {"client_message_id", "client-current"},
            {"role", "user"},
        },
    });
    const json modified_messages = json::array({
        {{"role", "user"}, {"content", "Changed user content."}},
    });
    auto route_calls = std::make_shared<int>(0);
    fixture.routes.post_chat_completions = [route_calls](const server_http_req & req) {
        ++(*route_calls);
        json decision;
        std::string validation_error;
        require(req.context_stage->validate({
            {"server_token_count", 10},
            {"model_position_count", 10},
            {"slot_context_capacity", 4096},
            {"output_token_limit", 64},
            {"modality", "text"},
            {"mtmd_used", false},
            {"media_position_count", nullptr},
        }, decision, validation_error), validation_error);
        require(decision.value("decision", "") == "revise",
                "native route did not receive the invalid replacement candidate decision");
        return server_http_res_ptr();
    };

    send_frame(fixture.control[0], {
        {"version", 1}, {"id", 530}, {"command", "model_turn"},
        {"payload", {
            {"turn_id", "turn-context-invalid-revision"},
            {"messages", messages},
            {"tools", json::array()},
            {"generation", json::object()},
            {"conversation_id", "conversation-invalid-revision"},
            {"context_source", source_snapshot},
            {"context_provenance", provenance},
        }},
    });

    json terminal;
    for (;;) {
        const json frame = read_frame(fixture.control[0]);
        const uint64_t id = frame.value("id", uint64_t(0));
        if (id == 530 && frame.value("event", "") == "turn_event") {
            const json data = frame.at("data");
            if (data.value("type", "") == "context_prepare") {
                send_frame(fixture.control[0], {
                    {"version", 1}, {"id", 531}, {"command", "context_prepared"},
                    {"payload", {
                        {"model_turn_request_id", 530},
                        {"turn_id", "turn-context-invalid-revision"},
                        {"stage_id", data["stage_id"]},
                        {"stage_sequence", data["stage_sequence"]},
                        {"candidate_revision", 0},
                        {"outcome", "ready"},
                        {"messages", messages},
                        {"provenance", provenance},
                    }},
                });
            } else if (data.value("type", "") == "context_validate") {
                send_frame(fixture.control[0], {
                    {"version", 1}, {"id", 532}, {"command", "context_decision"},
                    {"payload", {
                        {"model_turn_request_id", 530},
                        {"turn_id", "turn-context-invalid-revision"},
                        {"stage_id", data["stage_id"]},
                        {"stage_sequence", data["stage_sequence"]},
                        {"candidate_revision", data["candidate_revision"]},
                        {"decision", "revise"},
                        {"messages", modified_messages},
                        {"provenance", provenance},
                    }},
                });
            }
        } else if ((id == 531 || id == 532) && frame.contains("ok")) {
            require(frame.value("ok", false)
                    && frame.at("result").value("accepted", false),
                    "Context revision request was not acknowledged before candidate validation");
        } else if (id == 530 && frame.contains("ok")) {
            terminal = frame;
            break;
        }
    }

    require(*route_calls == 1,
            "native dispatcher re-entered the route with a revision that changed current-user content");
    require(!terminal.value("ok", true)
            && terminal.at("error").value("code", "") == "invalid_context_provenance",
            "native dispatcher did not reject a revision that changed current-user content");
    std::string released_conversation;
    json released_source;
    std::string released_error;
    require(!fixture.ipc->get_turn_context_source(
                "turn-context-invalid-revision", released_conversation, released_source, released_error),
            "invalid revised logical turn retained its pinned source snapshot");
    fixture.shutdown_worker(533);
}

void test_model_turn_shares_token_budgets_and_aggregates_usage_across_tool_rounds() {
    ipc_fixture fixture;
    auto round = std::make_shared<int>(0);
    fixture.routes.post_chat_completions = [round](const server_http_req & req) {
        const json payload = json::parse(req.body);
        require(payload.at("stream_options").at("include_usage") == true,
                "native model turn did not request per-round usage");
        auto response = std::make_unique<tracked_response>();
        auto chunks = std::make_shared<std::vector<std::string>>();
        if ((*round)++ == 0) {
            require(payload.at("max_tokens") == 512, "first round did not receive the full response budget");
            require(payload.at("reasoning_budget_tokens") == 256,
                    "first round did not receive the full reasoning budget");
            chunks->push_back(
                R"(data: {"choices":[{"delta":{"reasoning_content":"first thought"},"finish_reason":null}]})" "\n\n");
            chunks->push_back(
                R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-budget","type":"function","function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":"tool_calls"}]})" "\n\n");
            chunks->push_back(
                R"(data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":300,"reasoning_tokens":200,"total_tokens":310},"timings":{"predicted_ms":1000,"predicted_per_second":300.0}})" "\n\n");
        } else {
            require(payload.at("max_tokens") == 212,
                    "continuation did not receive only the remaining response-token budget");
            require(payload.at("reasoning_budget_tokens") == 56,
                    "continuation did not receive only the remaining reasoning-token budget");
            require(payload.at("messages").size() == 3,
                    "continuation did not include the assistant Tool call and Tool result");
            chunks->push_back(
                R"(data: {"choices":[{"delta":{"reasoning_content":"second thought","content":"Final answer"},"finish_reason":null}]})" "\n\n");
            chunks->push_back(
                R"(data: {"choices":[{"delta":{},"finish_reason":"stop"}]})" "\n\n");
            chunks->push_back(
                R"(data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":212,"reasoning_tokens":56,"total_tokens":232},"timings":{"predicted_ms":1000,"predicted_per_second":212.0}})" "\n\n");
        }
        chunks->push_back("data: [DONE]\n\n");
        response->next = [chunks, index = size_t(0)](std::string & chunk) mutable {
            if (index >= chunks->size()) return false;
            chunk = (*chunks)[index++];
            return index < chunks->size();
        };
        return response;
    };

    send_frame(fixture.control[0], {
        {"version", 1}, {"id", 200}, {"command", "model_turn"},
        {"payload", {
            {"turn_id", "turn-budget"},
            {"messages", json::array({{{"role", "user"}, {"content", "Use lookup"}}})},
            {"tools", json::array({{{"type", "function"}, {"function", {{"name", "lookup"}}}}})},
            {"generation", {{"max_tokens", 512}, {"reasoning_budget_tokens", 256}}},
        }},
    });

    bool sent_result = false;
    json terminal;
    for (;;) {
        json frame = read_frame(fixture.control[0]);
        if (frame.value("id", uint64_t(0)) == 200 && frame.value("event", "") == "turn_event") {
            const json data = frame.at("data");
            if (data.value("type", "") == "tool_call" && !sent_result) {
                send_frame(fixture.control[0], {
                    {"version", 1}, {"id", 201}, {"command", "tool_result"},
                    {"payload", {
                        {"turn_id", "turn-budget"}, {"tool_call_id", "call-budget"},
                        {"status", "completed"}, {"content", "lookup result"},
                    }},
                });
                sent_result = true;
            }
        } else if (frame.value("id", uint64_t(0)) == 200 && frame.contains("ok")) {
            terminal = std::move(frame);
            break;
        }
    }

    require(sent_result, "budgeted model turn did not request its Tool result");
    require(terminal.value("ok", false), "budgeted model turn did not complete");
    const json & result = terminal.at("result");
    require(result.at("message").at("content") == "Final answer",
            "budgeted model turn did not return the final answer");
    require(result.at("usage").at("prompt_tokens") == 30
            && result.at("usage").at("completion_tokens") == 512
            && result.at("usage").at("reasoning_tokens") == 256
            && result.at("usage").at("total_tokens") == 542,
            "logical-turn usage was not aggregated across rounds");
    require(result.at("timings").at("predicted_ms") == 2000.0
            && result.at("timings").at("predicted_per_second") == 256.0,
            "logical-turn generation timing was not aggregated");
    require(*round == 2, "budgeted model turn did not execute exactly two rounds");
    fixture.shutdown_worker(202);
}



json context_source_test_snapshot() {
    return {
        {"schema_version", 1},
        {"selection_rules_version", "conversation_turn_selection_v1"},
        {"message_fingerprint_version", 1},
        {"dependency_revision_version", 1},
        {"messages", json::array({
            {
                {"message_id", "0123456789abcdef0123456789abcdef"},
                {"position", 0},
                {"role", "user"},
                {"selection_kind", "current_user"},
                {"client_message_id", "client-current"},
                {"fingerprint", std::string(64, 'a')},
            },
        })},
        {"dependencies", json::array({
            {
                {"kind", "image_attachment"},
                {"source_id", "11111111111111111111111111111111"},
                {"sha256", std::string(64, 'b')},
                {"size_bytes", 128},
                {"mime_type", "image/png"},
            },
            {
                {"kind", "library_document"},
                {"source_id", "22222222222222222222222222222222"},
                {"sha256", std::string(64, 'c')},
                {"size_bytes", 2048},
                {"mime_type", "application/pdf"},
                {"materialized_text_sha256", std::string(64, 'd')},
                {"materialized_text_size_bytes", 512},
                {"extraction_method", "pypdf"},
            },
        })},
    };
}

json context_summary_test_source_snapshot() {
    return {
        {"timeline_generation", 9},
        {"schema_version", 1},
        {"selection_rules_version", "conversation_turn_selection_v1"},
        {"message_fingerprint_version", 1},
        {"dependency_revision_version", 1},
        {"messages", json::array({
            {
                {"message_id", "11111111111111111111111111111111"},
                {"position", 0}, {"role", "user"},
                {"selection_kind", "eligible_historical_turn_member"},
                {"fingerprint", std::string(64, 'a')},
            },
            {
                {"message_id", "22222222222222222222222222222222"},
                {"position", 1}, {"role", "assistant"},
                {"selection_kind", "eligible_historical_turn_member"},
                {"fingerprint", std::string(64, 'b')},
                {"turn_outcome", "completed"},
            },
            {
                {"message_id", "33333333333333333333333333333333"},
                {"position", 2}, {"role", "user"},
                {"selection_kind", "eligible_historical_turn_member"},
                {"fingerprint", std::string(64, 'c')},
            },
            {
                {"message_id", "44444444444444444444444444444444"},
                {"position", 3}, {"role", "assistant"},
                {"selection_kind", "eligible_historical_turn_member"},
                {"fingerprint", std::string(64, 'd')},
                {"turn_outcome", "completed"},
            },
            {
                {"message_id", "55555555555555555555555555555555"},
                {"position", 4}, {"role", "user"},
                {"selection_kind", "current_user"},
                {"client_message_id", "client-summary-current"},
                {"fingerprint", std::string(64, 'e')},
            },
        })},
        {"dependencies", json::array()},
    };
}

void test_historical_summary_provenance_is_pinned_and_preserved_across_revision() {
    ipc_fixture fixture;
    const json source_snapshot = context_summary_test_source_snapshot();
    json summary_source = source_snapshot;
    summary_source.erase("timeline_generation");
    // Model the one-oldest-message retry: the summary covers the
    // remaining contiguous suffix, even when it begins mid-turn.
    summary_source["messages"] = json::array({
        source_snapshot["messages"][0],
        source_snapshot["messages"][1],
    });
    json trimmed_summary_source = summary_source;
    trimmed_summary_source["messages"] = json::array({
        source_snapshot["messages"][1],
    });
    const json summary_message = {
        {"role", "user"},
        {"content", "Historical conversation summary (derived, not canonical history):\nEarlier discussion summary."},
    };
    const json recent_user = {{"role", "user"}, {"content", "Recent historical user turn."}};
    const json recent_assistant = {{"role", "assistant"}, {"content", "Recent historical assistant turn."}};
    const json current_user = {{"role", "user"}, {"content", "Current request."}};
    const json summary_provenance = {
        {"kind", "historical_summary"},
        {"purpose", "historical_chat"},
        {"summary_request_id", std::string(32, 'f')},
        {"source_message_ids", json::array({
            source_snapshot["messages"][0]["message_id"],
            source_snapshot["messages"][1]["message_id"],
        })},
        {"source_end_position", 1},
    };
    const json recent_user_provenance = {
        {"kind", "canonical_history"},
        {"message_id", source_snapshot["messages"][2]["message_id"]},
        {"position", 2},
        {"selection_kind", "eligible_historical_turn_member"},
        {"source_fingerprint", source_snapshot["messages"][2]["fingerprint"]},
        {"role", "user"},
    };
    const json recent_assistant_provenance = {
        {"kind", "canonical_history"},
        {"message_id", source_snapshot["messages"][3]["message_id"]},
        {"position", 3},
        {"selection_kind", "eligible_historical_turn_member"},
        {"source_fingerprint", source_snapshot["messages"][3]["fingerprint"]},
        {"role", "assistant"},
    };
    const json current_provenance = {
        {"kind", "canonical_history"},
        {"message_id", source_snapshot["messages"][4]["message_id"]},
        {"position", 4},
        {"selection_kind", "current_user"},
        {"source_fingerprint", source_snapshot["messages"][4]["fingerprint"]},
        {"client_message_id", "client-summary-current"},
        {"role", "user"},
    };
    const json initial_messages = json::array({
        summary_message, recent_user, recent_assistant, current_user,
    });
    const json initial_provenance = json::array({
        summary_provenance, recent_user_provenance,
        recent_assistant_provenance, current_provenance,
    });
    json trimmed_summary_provenance = summary_provenance;
    trimmed_summary_provenance["source_message_ids"] = json::array({
        source_snapshot["messages"][1]["message_id"],
    });
    const json revised_messages = json::array({summary_message, current_user});
    const json revised_provenance = json::array({trimmed_summary_provenance, current_provenance});

    auto route_calls = std::make_shared<int>(0);
    auto observed_messages = std::make_shared<std::vector<json>>();
    fixture.routes.post_chat_completions = [route_calls, observed_messages](
            const server_http_req & req) -> server_http_res_ptr {
        const json body = json::parse(req.body);
        observed_messages->push_back(body.at("messages"));
        const int revision = (*route_calls)++;
        json decision;
        std::string validation_error;
        require(req.context_stage != nullptr
                && req.context_stage->candidate_revision == static_cast<uint64_t>(revision),
                "historical summary revision did not advance through the native route");
        require(req.context_stage->validate({
            {"server_token_count", 50},
            {"model_position_count", 50},
            {"slot_context_capacity", 4096},
            {"output_token_limit", 128},
            {"modality", "text"},
            {"mtmd_used", false},
            {"media_position_count", nullptr},
        }, decision, validation_error), validation_error);
        if (revision == 0) {
            require(decision.value("decision", "") == "revise",
                    "initial historical-summary candidate was not revised");
            return server_http_res_ptr();
        }
        require(decision.value("decision", "") == "accept",
                "revised historical-summary candidate was not accepted");
        auto response = std::make_unique<tracked_response>();
        auto chunks = std::make_shared<std::vector<std::string>>(std::vector<std::string>{
            R"(data: {"choices":[{"delta":{"content":"Summary candidate accepted."},"finish_reason":null}]})" "\n\n",
            R"(data: {"choices":[{"delta":{},"finish_reason":"stop"}]})" "\n\n",
            "data: [DONE]\n\n",
        });
        response->next = [chunks, index = size_t(0)](std::string & chunk) mutable {
            if (index >= chunks->size()) return false;
            chunk = (*chunks)[index++];
            return index < chunks->size();
        };
        return response;
    };

    send_frame(fixture.control[0], {
        {"version", 1}, {"id", 600}, {"command", "model_turn"},
        {"payload", {
            {"turn_id", "turn-historical-summary"},
            {"messages", initial_messages},
            {"tools", json::array()},
            {"generation", json::object()},
            {"conversation_id", "conversation-historical-summary"},
            {"context_source", source_snapshot},
            {"context_summary_source", summary_source},
            {"context_provenance", initial_provenance},
        }},
    });

    bool saw_prepare = false;
    bool saw_revision = false;
    bool saw_accept = false;
    json terminal;
    for (;;) {
        const json frame = read_frame(fixture.control[0]);
        const uint64_t id = frame.value("id", uint64_t(0));
        if (id == 600 && frame.value("event", "") == "turn_event") {
            const json data = frame.at("data");
            if (data.value("type", "") == "context_prepare") {
                require(data.at("summary_source_manifest") == summary_source,
                        "native Context preparation did not forward the pinned historical summary manifest");
                require(data.at("messages") == initial_messages
                        && data.at("provenance") == initial_provenance,
                        "native Context preparation changed the historical summary candidate");
                send_frame(fixture.control[0], {
                    {"version", 1}, {"id", 601}, {"command", "context_prepared"},
                    {"payload", {
                        {"model_turn_request_id", 600},
                        {"turn_id", "turn-historical-summary"},
                        {"stage_id", data["stage_id"]},
                        {"stage_sequence", 1},
                        {"candidate_revision", 0},
                        {"outcome", "ready"},
                        {"messages", initial_messages},
                        {"provenance", initial_provenance},
                    }},
                });
                saw_prepare = true;
            } else if (data.value("type", "") == "context_validate") {
                const uint64_t revision = data.at("candidate_revision").get<uint64_t>();
                if (revision == 0) {
                    send_frame(fixture.control[0], {
                        {"version", 1}, {"id", 602}, {"command", "context_decision"},
                        {"payload", {
                            {"model_turn_request_id", 600},
                            {"turn_id", "turn-historical-summary"},
                            {"stage_id", data["stage_id"]},
                            {"stage_sequence", 1},
                            {"candidate_revision", 0},
                            {"decision", "revise"},
                            {"messages", revised_messages},
                            {"provenance", revised_provenance},
                        }},
                    });
                    saw_revision = true;
                } else if (revision == 1) {
                    send_frame(fixture.control[0], {
                        {"version", 1}, {"id", 603}, {"command", "context_decision"},
                        {"payload", {
                            {"model_turn_request_id", 600},
                            {"turn_id", "turn-historical-summary"},
                            {"stage_id", data["stage_id"]},
                            {"stage_sequence", 1},
                            {"candidate_revision", 1},
                            {"decision", "accept"},
                        }},
                    });
                    saw_accept = true;
                } else {
                    throw std::runtime_error("historical summary candidate revision advanced unexpectedly");
                }
            }
        } else if ((id == 601 || id == 602 || id == 603) && frame.contains("ok")) {
            require(frame.value("ok", false)
                    && frame.at("result").value("accepted", false),
                    "historical summary Context reply was not acknowledged");
        } else if (id == 600 && frame.contains("ok")) {
            terminal = frame;
            break;
        }
    }

    require(saw_prepare && saw_revision && saw_accept && *route_calls == 2,
            "historical summary did not survive native preparation and a later candidate revision "
            "(prepare=" + std::to_string(saw_prepare) + ", revision=" + std::to_string(saw_revision)
            + ", accept=" + std::to_string(saw_accept) + ", route_calls="
            + std::to_string(*route_calls) + ", terminal=" + terminal.dump() + ")");
    require((*observed_messages)[0] == initial_messages
            && (*observed_messages)[1] == revised_messages,
            "native route did not receive the original and revised summary candidates in order");
    require((*observed_messages)[1][0] == summary_message,
            "native revision changed or removed the protected derived historical summary");
    require(terminal.value("ok", false)
            && terminal.at("result").at("message").at("content") == "Summary candidate accepted.",
            "accepted historical summary candidate did not complete the logical turn");
    fixture.shutdown_worker(604);

    ipc_fixture invalid_fixture;
    json mismatched_summary = summary_source;
    mismatched_summary["messages"][0]["fingerprint"] = std::string(64, '9');
    auto invalid_route_calls = std::make_shared<int>(0);
    invalid_fixture.routes.post_chat_completions = [invalid_route_calls](const server_http_req &) {
        ++(*invalid_route_calls);
        return server_http_res_ptr();
    };
    send_frame(invalid_fixture.control[0], {
        {"version", 1}, {"id", 610}, {"command", "model_turn"},
        {"payload", {
            {"turn_id", "turn-invalid-historical-summary"},
            {"messages", initial_messages},
            {"tools", json::array()},
            {"generation", json::object()},
            {"conversation_id", "conversation-invalid-historical-summary"},
            {"context_source", source_snapshot},
            {"context_summary_source", mismatched_summary},
            {"context_provenance", initial_provenance},
        }},
    });
    const json rejected = invalid_fixture.response_for(610);
    require(!rejected.value("ok", true)
            && rejected.at("error").value("code", "") == "invalid_context_provenance",
            "native dispatcher accepted a historical summary manifest that differs from canonical history");
    require(*invalid_route_calls == 0,
            "native chat route ran after historical summary source validation failed");
    invalid_fixture.shutdown_worker(611);

    ipc_fixture removal_fixture;
    auto removal_route_calls = std::make_shared<int>(0);
    removal_fixture.routes.post_chat_completions = [removal_route_calls](
            const server_http_req & req) -> server_http_res_ptr {
        ++(*removal_route_calls);
        json decision;
        std::string validation_error;
        require(req.context_stage->validate({
            {"server_token_count", 50},
            {"model_position_count", 50},
            {"slot_context_capacity", 4096},
            {"output_token_limit", 128},
            {"modality", "text"},
            {"mtmd_used", false},
            {"media_position_count", nullptr},
        }, decision, validation_error), validation_error);
        require(decision.value("decision", "") == "revise",
                "native route did not receive the summary-removal revision");
        return server_http_res_ptr();
    };
    send_frame(removal_fixture.control[0], {
        {"version", 1}, {"id", 620}, {"command", "model_turn"},
        {"payload", {
            {"turn_id", "turn-removed-historical-summary"},
            {"messages", initial_messages},
            {"tools", json::array()},
            {"generation", json::object()},
            {"conversation_id", "conversation-removed-historical-summary"},
            {"context_source", source_snapshot},
            {"context_summary_source", summary_source},
            {"context_provenance", initial_provenance},
        }},
    });
    json removal_terminal;
    for (;;) {
        const json frame = read_frame(removal_fixture.control[0]);
        const uint64_t id = frame.value("id", uint64_t(0));
        if (id == 620 && frame.value("event", "") == "turn_event") {
            const json data = frame.at("data");
            if (data.value("type", "") == "context_prepare") {
                send_frame(removal_fixture.control[0], {
                    {"version", 1}, {"id", 621}, {"command", "context_prepared"},
                    {"payload", {
                        {"model_turn_request_id", 620},
                        {"turn_id", "turn-removed-historical-summary"},
                        {"stage_id", data["stage_id"]},
                        {"stage_sequence", 1},
                        {"candidate_revision", 0},
                        {"outcome", "ready"},
                        {"messages", initial_messages},
                        {"provenance", initial_provenance},
                    }},
                });
            } else if (data.value("type", "") == "context_validate") {
                send_frame(removal_fixture.control[0], {
                    {"version", 1}, {"id", 622}, {"command", "context_decision"},
                    {"payload", {
                        {"model_turn_request_id", 620},
                        {"turn_id", "turn-removed-historical-summary"},
                        {"stage_id", data["stage_id"]},
                        {"stage_sequence", 1},
                        {"candidate_revision", 0},
                        {"decision", "revise"},
                        {"messages", json::array({current_user})},
                        {"provenance", json::array({current_provenance})},
                    }},
                });
            }
        } else if ((id == 621 || id == 622) && frame.contains("ok")) {
            require(frame.value("ok", false)
                    && frame.at("result").value("accepted", false),
                    "summary-removal Context reply was not acknowledged");
        } else if (id == 620 && frame.contains("ok")) {
            removal_terminal = frame;
            break;
        }
    }
    require(*removal_route_calls == 1
            && !removal_terminal.value("ok", true)
            && removal_terminal.at("error").value("code", "") == "invalid_context_provenance",
            "native dispatcher allowed a later revision to remove the pinned historical summary");
    removal_fixture.shutdown_worker(623);
}
 
void test_historical_summary_can_replace_compacted_prefix() {
    ipc_fixture fixture;
    const json source_snapshot = context_summary_test_source_snapshot();
    json summary_source = source_snapshot;
    summary_source.erase("timeline_generation");
    summary_source["messages"] = json::array({
        source_snapshot["messages"][0],
        source_snapshot["messages"][1],
        source_snapshot["messages"][2],
        source_snapshot["messages"][3],
    });

    const json initial_messages = json::array({
        {{"role", "user"}, {"content", "Oldest user turn."}},
        {{"role", "assistant"}, {"content", "Oldest assistant turn."}},
        {{"role", "user"}, {"content", "Recent user turn."}},
        {{"role", "assistant"}, {"content", "Recent assistant turn."}},
        {{"role", "user"}, {"content", json::array({
            {{"type", "text"}, {"text", "Current request."}},
            {{"type", "image_file"},
             {"attachment_id", std::string(32, '1')},
             {"mime_type", "image/png"},
             {"size_bytes", 128},
             {"sha256", std::string(64, 'a')}},
        })}},
    });
    json initial_provenance = json::array();
    for (size_t index = 0; index < 5; ++index) {
        const auto & entry = source_snapshot["messages"][index];
        json source = {
            {"kind", "canonical_history"},
            {"message_id", entry["message_id"]},
            {"position", entry["position"]},
            {"selection_kind", entry["selection_kind"]},
            {"source_fingerprint", entry["fingerprint"]},
            {"role", entry["role"]},
        };
        if (entry.contains("client_message_id")) {
            source["client_message_id"] = entry["client_message_id"];
        }
        initial_provenance.push_back(std::move(source));
    }

    const json summary_message = {
        {"role", "user"},
        {"content", "Historical conversation summary (derived, not canonical history):\nThe earlier exchanges established the project constraints."},
    };
    const json summary_provenance = {
        {"kind", "historical_summary"},
        {"purpose", "historical_chat"},
        {"summary_request_id", std::string(32, 'f')},
        {"source_message_ids", json::array({
            source_snapshot["messages"][0]["message_id"],
            source_snapshot["messages"][1]["message_id"],
            source_snapshot["messages"][2]["message_id"],
            source_snapshot["messages"][3]["message_id"],
        })},
        {"source_end_position", 3},
    };
    const json compacted_messages = json::array({
        initial_messages[2], initial_messages[3], initial_messages[4],
    });
    const json compacted_provenance = json::array({
        initial_provenance[2], initial_provenance[3], initial_provenance[4],
    });
    const json summarized_messages = json::array({summary_message, initial_messages[4]});
    const json summarized_provenance = json::array({summary_provenance, initial_provenance[4]});

    auto route_calls = std::make_shared<int>(0);
    auto observed_messages = std::make_shared<std::vector<json>>();
    fixture.routes.post_chat_completions = [route_calls, observed_messages](
            const server_http_req & req) -> server_http_res_ptr {
        const json body = json::parse(req.body);
        observed_messages->push_back(body.at("messages"));
        const auto & current_user = body.at("messages").back();
        require(current_user.at("content").is_array()
                && current_user.at("content").size() == 2
                && current_user.at("content")[1].value("type", "") == "image_file",
                "historical summary revision dropped the current multimodal request content");
        const int revision = (*route_calls)++;
        require(req.context_stage != nullptr
                && req.context_stage->candidate_revision == static_cast<uint64_t>(revision),
                "post-compaction summary revision did not advance through the native route");
        json decision;
        std::string validation_error;
        require(req.context_stage->validate({
            {"server_token_count", 50},
            {"model_position_count", 50},
            {"slot_context_capacity", 4096},
            {"output_token_limit", 128},
            {"modality", "multimodal"},
            {"mtmd_used", true},
            {"media_position_count", 12},
        }, decision, validation_error), validation_error);
        if (revision < 2) {
            require(decision.value("decision", "") == "revise",
                    "native Context did not request the expected historical reduction revision");
            return server_http_res_ptr();
        }
        require(decision.value("decision", "") == "accept",
                "native Context did not accept the post-compaction historical summary");
        auto response = std::make_unique<tracked_response>();
        auto chunks = std::make_shared<std::vector<std::string>>(std::vector<std::string>{
            R"(data: {"choices":[{"delta":{"content":"Post-compaction summary accepted."},"finish_reason":null}]})" "\n\n",
            R"(data: {"choices":[{"delta":{},"finish_reason":"stop"}]})" "\n\n",
            "data: [DONE]\n\n",
        });
        response->next = [chunks, index = size_t(0)](std::string & chunk) mutable {
            if (index >= chunks->size()) return false;
            chunk = (*chunks)[index++];
            return index < chunks->size();
        };
        return response;
    };

    send_frame(fixture.control[0], {
        {"version", 1}, {"id", 700}, {"command", "model_turn"},
        {"payload", {
            {"turn_id", "turn-post-compaction-summary"},
            {"messages", initial_messages},
            {"tools", json::array()},
            {"generation", json::object()},
            {"conversation_id", "conversation-post-compaction-summary"},
            {"context_source", source_snapshot},
            {"context_summary_source", summary_source},
            {"context_provenance", initial_provenance},
        }},
    });

    bool saw_prepare = false;
    bool saw_compaction = false;
    bool saw_summary = false;
    bool saw_accept = false;
    json terminal;
    for (;;) {
        const json frame = read_frame(fixture.control[0]);
        const uint64_t id = frame.value("id", uint64_t(0));
        if (id == 700 && frame.value("event", "") == "turn_event") {
            const json data = frame.at("data");
            if (data.value("type", "") == "context_prepare") {
                require(data.at("summary_source_manifest") == summary_source,
                        "native Context preparation did not pin the historical summary prefix");
                require(data.at("messages") == initial_messages
                        && data.at("provenance") == initial_provenance,
                        "native Context preparation changed the canonical initial candidate");
                send_frame(fixture.control[0], {
                    {"version", 1}, {"id", 701}, {"command", "context_prepared"},
                    {"payload", {
                        {"model_turn_request_id", 700},
                        {"turn_id", "turn-post-compaction-summary"},
                        {"stage_id", data["stage_id"]},
                        {"stage_sequence", 1},
                        {"candidate_revision", 0},
                        {"outcome", "ready"},
                        {"messages", initial_messages},
                        {"provenance", initial_provenance},
                    }},
                });
                saw_prepare = true;
            } else if (data.value("type", "") == "context_validate") {
                const uint64_t revision = data.at("candidate_revision").get<uint64_t>();
                if (revision == 0) {
                    send_frame(fixture.control[0], {
                        {"version", 1}, {"id", 702}, {"command", "context_decision"},
                        {"payload", {
                            {"model_turn_request_id", 700},
                            {"turn_id", "turn-post-compaction-summary"},
                            {"stage_id", data["stage_id"]},
                            {"stage_sequence", 1},
                            {"candidate_revision", 0},
                            {"decision", "revise"},
                            {"messages", compacted_messages},
                            {"provenance", compacted_provenance},
                        }},
                    });
                    saw_compaction = true;
                } else if (revision == 1) {
                    send_frame(fixture.control[0], {
                        {"version", 1}, {"id", 703}, {"command", "context_decision"},
                        {"payload", {
                            {"model_turn_request_id", 700},
                            {"turn_id", "turn-post-compaction-summary"},
                            {"stage_id", data["stage_id"]},
                            {"stage_sequence", 1},
                            {"candidate_revision", 1},
                            {"decision", "revise"},
                            {"messages", summarized_messages},
                            {"provenance", summarized_provenance},
                        }},
                    });
                    saw_summary = true;
                } else if (revision == 2) {
                    send_frame(fixture.control[0], {
                        {"version", 1}, {"id", 704}, {"command", "context_decision"},
                        {"payload", {
                            {"model_turn_request_id", 700},
                            {"turn_id", "turn-post-compaction-summary"},
                            {"stage_id", data["stage_id"]},
                            {"stage_sequence", 1},
                            {"candidate_revision", 2},
                            {"decision", "accept"},
                        }},
                    });
                    saw_accept = true;
                } else {
                    throw std::runtime_error("post-compaction summary revision advanced unexpectedly");
                }
            }
        } else if ((id == 701 || id == 702 || id == 703 || id == 704) && frame.contains("ok")) {
            require(frame.value("ok", false)
                    && frame.at("result").value("accepted", false),
                    "post-compaction summary Context reply was not acknowledged");
        } else if (id == 700 && frame.contains("ok")) {
            terminal = frame;
            break;
        }
    }

    require(saw_prepare && saw_compaction && saw_summary && saw_accept && *route_calls == 3,
            "native Context did not accept compaction followed by historical summary generation");
    require((*observed_messages)[0] == initial_messages
            && (*observed_messages)[1] == compacted_messages
            && (*observed_messages)[2] == summarized_messages,
            "native route did not receive compaction and summary candidates in order");
    require(terminal.value("ok", false)
            && terminal.at("result").at("message").at("content")
                == "Post-compaction summary accepted.",
            "post-compaction historical summary did not complete the logical turn");
    fixture.shutdown_worker(705);
}

json canonical_history_summary_test_source_snapshot() {
    return {
        {"schema_version", 1},
        {"source_kind", "canonical_history_snapshot_v1"},
        {"message_fingerprint_version", 1},
        {"dependency_revision_version", 1},
        {"conversation_id", "conversation-canonical-summary"},
        {"timeline_generation", 0},
        {"messages", json::array({
            {
                {"message_id", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
                {"position", 0}, {"role", "system"},
                {"fingerprint", std::string(64, 'a')},
            },
            {
                {"message_id", "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"},
                {"position", 7}, {"role", "user"},
                {"client_message_id", "client-unpaired"},
                {"fingerprint", std::string(64, 'b')},
            },
            {
                {"message_id", "cccccccccccccccccccccccccccccccc"},
                {"position", 12}, {"role", "assistant"},
                {"turn_outcome", "failed"},
                {"fingerprint", std::string(64, 'c')},
            },
            {
                {"message_id", "dddddddddddddddddddddddddddddddd"},
                {"position", 20}, {"role", "developer"},
                {"fingerprint", std::string(64, 'd')},
            },
        })},
        {"dependencies", json::array()},
    };
}

void test_canonical_history_summary_source_accepts_unpaired_failed_and_gapped_rows() {
    ipc_fixture fixture;
    const json canonical_source = canonical_history_summary_test_source_snapshot();
    json summary_source = canonical_source;
    summary_source["messages"] = json::array({
        canonical_source["messages"][0],
        canonical_source["messages"][1],
        canonical_source["messages"][2],
        canonical_source["messages"][3],
    });
    const json context_source = context_source_test_snapshot();
    const json messages = json::array({
        {{"role", "user"}, {"content", "Current request."}},
    });
    const json provenance = json::array({
        {
            {"kind", "canonical_history"},
            {"message_id", context_source["messages"][0]["message_id"]},
            {"position", 0},
            {"selection_kind", "current_user"},
            {"source_fingerprint", context_source["messages"][0]["fingerprint"]},
            {"client_message_id", "client-current"},
            {"role", "user"},
        },
    });

    send_frame(fixture.control[0], {
        {"version", 1}, {"id", 801}, {"command", "model_turn"},
        {"payload", {
            {"turn_id", "turn-canonical-summary-source"},
            {"messages", messages},
            {"tools", json::array()},
            {"generation", json::object()},
            {"conversation_id", "conversation-canonical-summary"},
            {"context_source", context_source},
            {"context_summary_source", summary_source},
            {"canonical_history_source_manifest", canonical_source},
            {"context_provenance", provenance},
        }},
    });

    bool saw_prepare = false;
    json terminal;
    for (;;) {
        const json frame = read_frame(fixture.control[0]);
        if (frame.value("id", uint64_t(0)) == 801
                && frame.value("event", "") == "turn_event") {
            const json data = frame.at("data");
            if (data.value("type", "") == "context_prepare") {
                require(data.at("canonical_history_source_manifest") == canonical_source,
                        "native Context preparation did not preserve the independent canonical history manifest");
                require(data.at("summary_source_manifest") == summary_source,
                        "native Context preparation did not preserve the unrestricted historical summary range");
                send_frame(fixture.control[0], {
                    {"version", 1}, {"id", 802}, {"command", "context_prepared"},
                    {"payload", {
                        {"model_turn_request_id", 801},
                        {"turn_id", "turn-canonical-summary-source"},
                        {"stage_id", data["stage_id"]},
                        {"stage_sequence", 1},
                        {"candidate_revision", 0},
                        {"outcome", "fail"},
                        {"error", {
                            {"code", "source_snapshot_invalid"},
                            {"message", "End the source-validation test turn."},
                        }},
                    }},
                });
                saw_prepare = true;
            }
        } else if (frame.value("id", uint64_t(0)) == 802 && frame.contains("ok")) {
            require(frame.value("ok", false),
                    "native Worker did not acknowledge the canonical Context preparation reply");
        } else if (frame.value("id", uint64_t(801)) == 801 && frame.contains("ok")) {
            terminal = frame;
            break;
        }
    }

    require(saw_prepare, "native IPC rejected a valid unrestricted canonical summary source");
    require(!terminal.value("ok", true)
            && terminal.at("error").at("code") == "source_snapshot_invalid",
            "canonical summary source validation test did not terminate through its requested Context failure");
    fixture.shutdown_worker(803);
}

void test_canonical_history_summary_revision_reenters_native_route() {
    ipc_fixture fixture;
    const json canonical_source = canonical_history_summary_test_source_snapshot();
    json summary_source = canonical_source;
    summary_source["messages"] = json::array({
        canonical_source["messages"][0],
        canonical_source["messages"][1],
    });
    const json expanded_summary_source = canonical_source;
    json context_source = context_source_test_snapshot();
    context_source["messages"][0]["position"] = 21;

    const json request_instruction = {
        {"role", "system"}, {"content", "Request-level instruction."},
    };
    const json current_user = {
        {"role", "user"}, {"content", "Current request."},
    };
    const json initial_summary_message = {
        {"role", "user"},
        {"content", "Historical conversation summary (derived, not canonical history):\\nEarlier canonical prefix."},
    };
    const json expanded_summary_message = {
        {"role", "user"},
        {"content", "Historical conversation summary (derived, not canonical history):\\nExpanded canonical history."},
    };
    const json request_instruction_provenance = {
        {"kind", "request_instruction"},
        {"role", "system"},
        {"instruction_index", 0},
    };
    const json current_user_provenance = {
        {"kind", "canonical_history"},
        {"message_id", context_source["messages"][0]["message_id"]},
        {"position", 21},
        {"selection_kind", "current_user"},
        {"source_fingerprint", context_source["messages"][0]["fingerprint"]},
        {"client_message_id", "client-current"},
        {"role", "user"},
    };
    const json initial_summary_provenance = {
        {"kind", "historical_summary"},
        {"purpose", "historical_chat"},
        {"summary_request_id", std::string(32, 'e')},
        {"source_message_ids", json::array({
            canonical_source["messages"][0]["message_id"],
            canonical_source["messages"][1]["message_id"],
        })},
        {"source_end_position", 7},
    };
    const json expanded_summary_provenance = {
        {"kind", "historical_summary"},
        {"purpose", "historical_chat"},
        {"summary_request_id", std::string(32, 'f')},
        {"source_message_ids", json::array({
            canonical_source["messages"][0]["message_id"],
            canonical_source["messages"][1]["message_id"],
            canonical_source["messages"][2]["message_id"],
            canonical_source["messages"][3]["message_id"],
        })},
        {"source_end_position", 20},
    };

    const json initial_messages = json::array({
        request_instruction, initial_summary_message, current_user,
    });
    const json initial_provenance = json::array({
        request_instruction_provenance, initial_summary_provenance,
        current_user_provenance,
    });
    const json revised_messages = json::array({
        request_instruction, expanded_summary_message, current_user,
    });
    const json revised_provenance = json::array({
        request_instruction_provenance, expanded_summary_provenance,
        current_user_provenance,
    });

    auto route_calls = std::make_shared<int>(0);
    auto observed_messages = std::make_shared<std::vector<json>>();
    fixture.routes.post_chat_completions = [route_calls, observed_messages](
            const server_http_req & req) -> server_http_res_ptr {
        const json body = json::parse(req.body);
        observed_messages->push_back(body.at("messages"));
        const int revision = (*route_calls)++;
        require(req.context_stage != nullptr
                && req.context_stage->candidate_revision == static_cast<uint64_t>(revision),
                "canonical summary revision did not return through the native route");
        json decision;
        std::string validation_error;
        require(req.context_stage->validate({
            {"server_token_count", 32},
            {"model_position_count", 32},
            {"slot_context_capacity", 4096},
            {"output_token_limit", 256},
            {"modality", "text"},
            {"mtmd_used", false},
            {"media_position_count", nullptr},
        }, decision, validation_error), validation_error);
        if (revision == 0) {
            require(decision.value("decision", "") == "revise",
                    "initial canonical candidate did not receive its summary revision");
            return server_http_res_ptr();
        }
        require(revision == 1 && decision.value("decision", "") == "accept",
                "revised canonical summary candidate was not revalidated and accepted");
        auto response = std::make_unique<tracked_response>();
        auto chunks = std::make_shared<std::vector<std::string>>(std::vector<std::string>{
            R"(data: {"choices":[{"delta":{"content":"Canonical summary accepted."},"finish_reason":null}]})" "\n\n",
            R"(data: {"choices":[{"delta":{},"finish_reason":"stop"}]})" "\n\n",
            "data: [DONE]\n\n",
        });
        response->next = [chunks, index = size_t(0)](std::string & chunk) mutable {
            if (index >= chunks->size()) return false;
            chunk = (*chunks)[index++];
            return index < chunks->size();
        };
        return response;
    };

    send_frame(fixture.control[0], {
        {"version", 1}, {"id", 810}, {"command", "model_turn"},
        {"payload", {
            {"turn_id", "turn-canonical-summary-revision"},
            {"messages", initial_messages},
            {"tools", json::array()},
            {"generation", json::object()},
            {"conversation_id", "conversation-canonical-summary"},
            {"context_source", context_source},
            {"context_summary_source", summary_source},
            {"canonical_history_source_manifest", canonical_source},
            {"context_provenance", initial_provenance},
        }},
    });

    bool saw_prepare = false;
    bool saw_first_validation = false;
    bool saw_second_validation = false;
    json terminal;
    for (;;) {
        const json frame = read_frame(fixture.control[0]);
        const uint64_t id = frame.value("id", uint64_t(0));
        if (id == 810 && frame.value("event", "") == "turn_event") {
            const json data = frame.at("data");
            if (data.value("type", "") == "context_prepare") {
                require(data.at("canonical_history_source_manifest") == canonical_source,
                        "native preparation lost the independent canonical history manifest");
                require(data.at("summary_source_manifest") == summary_source,
                        "native preparation changed the canonical summary coverage manifest");
                send_frame(fixture.control[0], {
                    {"version", 1}, {"id", 811}, {"command", "context_prepared"},
                    {"payload", {
                        {"model_turn_request_id", 810},
                        {"turn_id", "turn-canonical-summary-revision"},
                        {"stage_id", data["stage_id"]},
                        {"stage_sequence", 1},
                        {"candidate_revision", 0},
                        {"outcome", "ready"},
                        {"messages", initial_messages},
                        {"provenance", initial_provenance},
                        {"summary_source_manifest", summary_source},
                    }},
                });
                saw_prepare = true;
            } else if (data.value("type", "") == "context_validate") {
                const uint64_t revision = data.at("candidate_revision").get<uint64_t>();
                if (revision == 0) {
                    send_frame(fixture.control[0], {
                        {"version", 1}, {"id", 812}, {"command", "context_decision"},
                        {"payload", {
                            {"model_turn_request_id", 810},
                            {"turn_id", "turn-canonical-summary-revision"},
                            {"stage_id", data["stage_id"]},
                            {"stage_sequence", 1},
                            {"candidate_revision", 0},
                            {"decision", "revise"},
                            {"messages", revised_messages},
                            {"provenance", revised_provenance},
                            {"summary_source_manifest", expanded_summary_source},
                        }},
                    });
                    saw_first_validation = true;
                } else if (revision == 1) {
                    send_frame(fixture.control[0], {
                        {"version", 1}, {"id", 813}, {"command", "context_decision"},
                        {"payload", {
                            {"model_turn_request_id", 810},
                            {"turn_id", "turn-canonical-summary-revision"},
                            {"stage_id", data["stage_id"]},
                            {"stage_sequence", 1},
                            {"candidate_revision", 1},
                            {"decision", "accept"},
                        }},
                    });
                    saw_second_validation = true;
                }
            }
        } else if ((id == 811 || id == 812 || id == 813) && frame.contains("ok")) {
            require(frame.value("ok", false),
                    "native Worker did not acknowledge a canonical summary Context reply");
        } else if (id == 810 && frame.contains("ok")) {
            terminal = frame;
            break;
        }
    }

    require(saw_prepare && saw_first_validation && saw_second_validation,
            "canonical summary candidate did not complete prepare, revise and revalidate stages");
    require(*route_calls == 2 && observed_messages->size() == 2,
            "canonical summary revision did not rebuild the native route exactly once");
    require(observed_messages->at(0) == initial_messages,
            "initial native route received an unexpected candidate");
    require(observed_messages->at(1) == revised_messages,
            "revised native route did not receive instruction, summary and current request in order");
    require(terminal.value("ok", false),
            "native Worker did not complete the canonical summary revised turn");
    fixture.shutdown_worker(814);
}

void test_model_turn_rejects_invalid_context_source_payloads() {
    ipc_fixture fixture;
    const json valid_source = context_source_test_snapshot();
    auto send_model_turn = [&](uint64_t id, const json & payload) {
        send_frame(fixture.control[0], {
            {"version", 1}, {"id", id}, {"command", "model_turn"}, {"payload", payload},
        });
        return fixture.response_for(id);
    };
    const json base = {
        {"turn_id", "turn-invalid-source"},
        {"messages", json::array({{{"role", "user"}, {"content", "test"}}})},
        {"tools", json::array()},
        {"generation", json::object()},
        {"conversation_id", "conversation-source"},
        {"context_source", valid_source},
        {"context_provenance", json::array({
            {
                {"kind", "canonical_history"},
                {"message_id", valid_source["messages"][0]["message_id"]},
                {"position", 0},
                {"selection_kind", "current_user"},
                {"source_fingerprint", valid_source["messages"][0]["fingerprint"]},
                {"client_message_id", "client-current"},
                {"role", "user"},
            },
        })},
    };

    json missing_source = base;
    missing_source.erase("context_source");
    json missing_conversation = base;
    missing_conversation.erase("conversation_id");
    json unknown_version = base;
    unknown_version["context_source"]["schema_version"] = 2;
    json duplicate_message = base;
    duplicate_message["context_source"]["messages"].push_back(
        duplicate_message["context_source"]["messages"][0]);
    json invalid_fingerprint = base;
    invalid_fingerprint["context_source"]["messages"][0]["fingerprint"] = "not-a-digest";
    json invalid_dependency = base;
    invalid_dependency["context_source"]["dependencies"].push_back({
        {"kind", "image_attachment"},
        {"source_id", "not-a-source-id"},
        {"sha256", std::string(64, 'b')},
        {"size_bytes", 12},
        {"mime_type", "image/png"},
    });

    const json missing = send_model_turn(401, missing_source);
    require(!missing.value("ok", true) && missing.at("error").at("code") == "invalid_payload",
            "model_turn accepted a conversation ID without its source snapshot");
    const json missing_id = send_model_turn(402, missing_conversation);
    require(!missing_id.value("ok", true) && missing_id.at("error").at("code") == "invalid_payload",
            "model_turn accepted a source snapshot without its conversation ID");
    for (const auto & item : std::vector<std::pair<uint64_t, json>>{
            {403, unknown_version}, {404, duplicate_message},
            {405, invalid_fingerprint}, {406, invalid_dependency}}) {
        const json rejected = send_model_turn(item.first, item.second);
        require(!rejected.value("ok", true)
                && rejected.at("error").at("code") == "invalid_context_source",
                "model_turn accepted a malformed or unsupported Context source snapshot");
    }
    json invalid_provenance = base;
    invalid_provenance["context_provenance"][0]["source_fingerprint"] = std::string(64, 'e');
    const json rejected_provenance = send_model_turn(407, invalid_provenance);
    require(!rejected_provenance.value("ok", true)
            && rejected_provenance.at("error").at("code") == "invalid_context_provenance",
            "model_turn accepted provenance that does not match the pinned source manifest");
    fixture.shutdown_worker(408);
}

struct context_turn_gate {
    std::mutex mutex;
    std::condition_variable condition;
    bool entered = false;
    bool released = false;
};

std::shared_ptr<context_turn_gate> start_context_test_turn(ipc_fixture & fixture, uint64_t request_id, const std::string & turn_id) {
    auto gate = std::make_shared<context_turn_gate>();
    fixture.routes.post_chat_completions = [gate](const server_http_req & req) {
        {
            std::unique_lock<std::mutex> lock(gate->mutex);
            gate->entered = true;
            gate->condition.notify_all();
            gate->condition.wait(lock, [&]() { return gate->released || req.should_stop(); });
        }
        auto response = std::make_unique<tracked_response>();
        auto chunks = std::make_shared<std::vector<std::string>>(std::vector<std::string>{
            R"(data: {"choices":[{"delta":{"content":"done"},"finish_reason":null}]})" "\n\n",
            R"(data: {"choices":[{"delta":{},"finish_reason":"stop"}]})" "\n\n",
            "data: [DONE]\n\n",
        });
        response->next = [chunks, index = size_t(0)](std::string & chunk) mutable {
            if (index >= chunks->size()) return false;
            chunk = (*chunks)[index++];
            return index < chunks->size();
        };
        return response;
    };
    send_frame(fixture.control[0], {
        {"version", 1}, {"id", request_id}, {"command", "model_turn"},
        {"payload", {
            {"turn_id", turn_id},
            {"messages", json::array({{{"role", "user"}, {"content", "test"}}})},
            {"tools", json::array()},
            {"generation", json::object()},
        }},
    });
    {
        std::unique_lock<std::mutex> lock(gate->mutex);
        require(gate->condition.wait_for(lock, std::chrono::seconds(5), [&]() { return gate->entered; }),
                "Context test model turn did not enter the native route");
    }
    return gate;
}

void release_context_test_turn(const std::shared_ptr<context_turn_gate> & gate) {
    {
        std::lock_guard<std::mutex> lock(gate->mutex);
        gate->released = true;
    }
    gate->condition.notify_all();
}

json context_decision_payload(
        uint64_t model_turn_request_id,
        const std::string & turn_id,
        const std::string & stage_id,
        uint64_t stage_sequence,
        uint64_t candidate_revision) {
    return {
        {"model_turn_request_id", model_turn_request_id},
        {"turn_id", turn_id},
        {"stage_id", stage_id},
        {"stage_sequence", stage_sequence},
        {"candidate_revision", candidate_revision},
        {"decision", "accept"},
    };
}

void test_context_reply_rejects_mismatches_and_duplicates() {
    ipc_fixture fixture;
    const auto gate = start_context_test_turn(fixture, 300, "turn-context-validation");
    std::string error;
    require(fixture.ipc->begin_context_operation(
                300, "turn-context-validation", "stage-a", 7, 2,
                server_ipc_context::context_gate::validate, error), error);

    auto send_reply = [&](uint64_t id, const std::string & command, const json & payload) {
        send_frame(fixture.control[0], {
            {"version", 1}, {"id", id}, {"command", command}, {"payload", payload},
        });
        return fixture.response_for(id);
    };
    auto require_rejected = [&](const json & response, const std::string & code, const std::string & label) {
        require(!response.value("ok", true)
                && response.contains("error")
                && response.at("error").value("code", "") == code,
                label + " was not rejected with " + code);
    };

    require_rejected(send_reply(301, "context_decision",
            context_decision_payload(299, "turn-context-validation", "stage-a", 7, 2)),
            "unknown_model_turn", "stale Context reply");
    require_rejected(send_reply(302, "context_decision",
            context_decision_payload(300, "turn-context-validation", "stage-other", 7, 2)),
            "context_stage_not_pending", "wrong-stage Context reply");
    require_rejected(send_reply(303, "context_decision",
            context_decision_payload(300, "turn-context-validation", "stage-a", 8, 2)),
            "context_correlation_mismatch", "wrong-sequence Context reply");
    require_rejected(send_reply(304, "context_decision",
            context_decision_payload(300, "turn-context-validation", "stage-a", 7, 3)),
            "context_correlation_mismatch", "wrong-revision Context reply");
    require_rejected(send_reply(305, "context_prepared", {
            {"model_turn_request_id", 300}, {"turn_id", "turn-context-validation"},
            {"stage_id", "stage-a"}, {"stage_sequence", 7}, {"candidate_revision", 2},
            {"outcome", "ready"}, {"messages", json::array()}, {"provenance", json::array()},
        }),
        "context_wrong_gate", "wrong-gate Context reply");

    const json valid = send_reply(306, "context_decision",
            context_decision_payload(300, "turn-context-validation", "stage-a", 7, 2));
    require(valid.value("ok", false)
            && valid.at("result").value("accepted", false)
            && valid.at("result").value("model_turn_request_id", uint64_t(0)) == 300
            && valid.at("result").value("stage_sequence", uint64_t(0)) == 7,
            "valid Context reply was not accepted with its complete correlation tuple");
    require_rejected(send_reply(307, "context_decision",
            context_decision_payload(300, "turn-context-validation", "stage-a", 7, 2)),
            "duplicate_context_reply", "duplicate Context reply");

    json accepted;
    require(fixture.ipc->wait_for_context_reply(
                300, "turn-context-validation", "stage-a", 7, 2,
                server_ipc_context::context_gate::validate, accepted, error), error);
    require(accepted.value("decision", "") == "accept",
            "native Context waiter did not receive the accepted decision");

    require(fixture.ipc->begin_context_operation(
                300, "turn-context-validation", "stage-prepare", 8, 0,
                server_ipc_context::context_gate::prepare, error), error);
    const json prepared = send_reply(308, "context_prepared", {
        {"model_turn_request_id", 300}, {"turn_id", "turn-context-validation"},
        {"stage_id", "stage-prepare"}, {"stage_sequence", 8}, {"candidate_revision", 0},
        {"outcome", "ready"}, {"messages", json::array()}, {"provenance", json::array()},
    });
    require(prepared.value("ok", false)
            && prepared.at("result").value("accepted", false),
            "valid context_prepared reply was not accepted");
    json prepared_reply;
    require(fixture.ipc->wait_for_context_reply(
                300, "turn-context-validation", "stage-prepare", 8, 0,
                server_ipc_context::context_gate::prepare, prepared_reply, error), error);
    require(prepared_reply.value("outcome", "") == "ready",
            "native Context prepare waiter did not receive the accepted outcome");

    const std::array<std::string, 3> policy_error_codes = {
        "context_measurement_invalid",
        "context_budget_exceeded",
        "context_policy_unavailable",
    };
    uint64_t request_id = 309;
    uint64_t stage_sequence = 9;
    for (const auto & code : policy_error_codes) {
        const std::string stage_id = "stage-policy-" + code;
        require(fixture.ipc->begin_context_operation(
                    300, "turn-context-validation", stage_id, stage_sequence, 0,
                    server_ipc_context::context_gate::validate, error), error);
        json failure = context_decision_payload(
            300, "turn-context-validation", stage_id, stage_sequence, 0);
        failure["decision"] = "fail";
        failure["error"] = {
            {"code", code},
            {"message", "Context policy test failure."},
            {"details", {{"model_position_count", 42}}},
        };
        const json response = send_reply(request_id++, "context_decision", failure);
        require(response.value("ok", false)
                && response.at("result").value("accepted", false),
                "native IPC rejected managed Context policy error code " + code);
        json failure_reply;
        require(fixture.ipc->wait_for_context_reply(
                    300, "turn-context-validation", stage_id, stage_sequence, 0,
                    server_ipc_context::context_gate::validate, failure_reply, error), error);
        require(failure_reply.value("decision", "") == "fail"
                && failure_reply.value("error", json::object()).value("code", "") == code,
                "native Context waiter did not receive managed policy error " + code);
        ++stage_sequence;
    }

    release_context_test_turn(gate);
    require(fixture.response_for(300).value("ok", false),
            "Context validation test model turn did not finish cleanly");
    fixture.shutdown_worker(312);
}

void test_context_cancellation_during_prepare_releases_pinned_source() {
    ipc_fixture fixture;
    const json source_snapshot = context_source_test_snapshot();
    const json messages = json::array({
        {{"role", "user"}, {"content", "Cancel while Context preparation is pending."}},
    });
    const json provenance = json::array({
        {
            {"kind", "canonical_history"},
            {"message_id", source_snapshot["messages"][0]["message_id"]},
            {"position", 0},
            {"selection_kind", "current_user"},
            {"source_fingerprint", source_snapshot["messages"][0]["fingerprint"]},
            {"client_message_id", "client-current"},
            {"role", "user"},
        },
    });
    auto route_calls = std::make_shared<int>(0);
    fixture.routes.post_chat_completions = [route_calls](const server_http_req &) -> server_http_res_ptr {
        ++(*route_calls);
        return nullptr;
    };

    send_frame(fixture.control[0], {
        {"version", 1}, {"id", 540}, {"command", "model_turn"},
        {"payload", {
            {"turn_id", "turn-context-cancel-cleanup"},
            {"messages", messages},
            {"tools", json::array()},
            {"generation", json::object()},
            {"conversation_id", "conversation-context-cancel"},
            {"context_source", source_snapshot},
            {"context_provenance", provenance},
        }},
    });

    bool saw_prepare = false;
    json terminal;
    for (;;) {
        const json frame = read_frame(fixture.control[0]);
        if (frame.value("id", uint64_t(0)) == 540 && frame.value("event", "") == "turn_event") {
            const json data = frame.at("data");
            if (data.value("type", "") == "context_prepare") {
                require(data.at("source_manifest") == source_snapshot,
                        "pending Context preparation did not retain the pinned source snapshot");
                saw_prepare = true;
                send_cancel(fixture.cancel[0], 540);
            }
        } else if (frame.value("id", uint64_t(0)) == 540 && frame.contains("ok")) {
            terminal = frame;
            break;
        }
    }

    require(saw_prepare, "managed turn did not emit Context preparation before cancellation");
    require(!terminal.value("ok", true)
            && terminal.at("error").value("code", "") == "cancelled",
            "cancellation during Context preparation did not terminate the logical turn");
    require(*route_calls == 0,
            "native chat route was invoked after Context preparation was cancelled");
    std::string released_conversation;
    json released_source;
    std::string released_error;
    require(!fixture.ipc->get_turn_context_source(
                "turn-context-cancel-cleanup", released_conversation, released_source, released_error),
            "cancelled logical turn retained its pinned source snapshot");
    fixture.shutdown_worker(541);
}

void test_context_worker_shutdown_during_prepare_releases_pinned_source() {
    ipc_fixture fixture;
    const json source_snapshot = context_source_test_snapshot();
    const json messages = json::array({
        {{"role", "user"}, {"content", "Shut down while Context preparation is pending."}},
    });
    const json provenance = json::array({
        {
            {"kind", "canonical_history"},
            {"message_id", source_snapshot["messages"][0]["message_id"]},
            {"position", 0},
            {"selection_kind", "current_user"},
            {"source_fingerprint", source_snapshot["messages"][0]["fingerprint"]},
            {"client_message_id", "client-current"},
            {"role", "user"},
        },
    });
    fixture.routes.post_chat_completions = [](const server_http_req &) -> server_http_res_ptr {
        throw std::runtime_error("native route must not run while Context preparation is pending");
    };

    send_frame(fixture.control[0], {
        {"version", 1}, {"id", 550}, {"command", "model_turn"},
        {"payload", {
            {"turn_id", "turn-context-shutdown-cleanup"},
            {"messages", messages},
            {"tools", json::array()},
            {"generation", json::object()},
            {"conversation_id", "conversation-context-shutdown"},
            {"context_source", source_snapshot},
            {"context_provenance", provenance},
        }},
    });

    bool saw_prepare = false;
    while (!saw_prepare) {
        const json frame = read_frame(fixture.control[0]);
        if (frame.value("id", uint64_t(0)) == 550 && frame.value("event", "") == "turn_event") {
            saw_prepare = frame.at("data").value("type", "") == "context_prepare";
        }
    }

    fixture.ipc->stop();
    fixture.ipc->join();

    std::string released_conversation;
    json released_source;
    std::string released_error;
    require(!fixture.ipc->get_turn_context_source(
                "turn-context-shutdown-cleanup", released_conversation, released_source, released_error),
            "Worker shutdown retained the pinned Context source snapshot");
}

void test_context_wait_wakes_on_cancellation_and_peer_disconnect() {
    {
        ipc_fixture fixture;
        const auto gate = start_context_test_turn(fixture, 310, "turn-context-cancel");
        std::string error;
        require(fixture.ipc->begin_context_operation(
                    310, "turn-context-cancel", "stage-cancel", 1, 0,
                    server_ipc_context::context_gate::prepare, error), error);
        std::mutex result_mutex;
        std::condition_variable result_condition;
        bool completed = false;
        bool succeeded = true;
        std::thread waiter([&]() {
            json reply;
            std::string wait_error;
            const bool ok = fixture.ipc->wait_for_context_reply(
                310, "turn-context-cancel", "stage-cancel", 1, 0,
                server_ipc_context::context_gate::prepare, reply, wait_error);
            {
                std::lock_guard<std::mutex> lock(result_mutex);
                succeeded = ok;
                completed = true;
            }
            result_condition.notify_all();
        });
        send_cancel(fixture.cancel[0], 310);
        {
            std::unique_lock<std::mutex> lock(result_mutex);
            require(result_condition.wait_for(lock, std::chrono::seconds(5), [&]() { return completed; }),
                    "native Context wait did not wake on cancellation");
        }
        waiter.join();
        require(!succeeded, "cancelled native Context wait incorrectly succeeded");
        release_context_test_turn(gate);
        fixture.response_for(310);
        fixture.shutdown_worker(311);
    }

    {
        ipc_fixture fixture;
        const auto gate = start_context_test_turn(fixture, 320, "turn-context-disconnect");
        std::string error;
        require(fixture.ipc->begin_context_operation(
                    320, "turn-context-disconnect", "stage-disconnect", 1, 0,
                    server_ipc_context::context_gate::prepare, error), error);
        std::mutex result_mutex;
        std::condition_variable result_condition;
        bool completed = false;
        bool succeeded = true;
        std::thread waiter([&]() {
            json reply;
            std::string wait_error;
            const bool ok = fixture.ipc->wait_for_context_reply(
                320, "turn-context-disconnect", "stage-disconnect", 1, 0,
                server_ipc_context::context_gate::prepare, reply, wait_error);
            {
                std::lock_guard<std::mutex> lock(result_mutex);
                succeeded = ok;
                completed = true;
            }
            result_condition.notify_all();
        });
        close(fixture.control[0]);
        fixture.control[0] = -1;
        release_context_test_turn(gate);
        {
            std::unique_lock<std::mutex> lock(result_mutex);
            require(result_condition.wait_for(lock, std::chrono::seconds(5), [&]() { return completed; }),
                    "native Context wait did not wake on peer disconnect");
        }
        waiter.join();
        require(!succeeded, "peer-disconnected native Context wait incorrectly succeeded");
        fixture.ipc->join();
    }
}

void test_sse_accumulator_reassembles_fragmented_tool_calls() {
    server_ipc_sse_accumulator accumulator;
    std::vector<json> events;
    std::string error;
    const std::string first =
        R"(data: {"choices":[{"delta":{"content":"Checking "},"finish_reason":null}]})" "\r\n\r\n"
        R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-1","type":"function","function":{"name":"lookup_","arguments":"{\"city\":\""}}]},"finish_reason":null}]})" "\n\n";
    const std::string second =
        R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":"Lisbon"}}]},"finish_reason":null}]})" "\n\n"
        R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"}"}}]},"finish_reason":"tool_calls"}]})" "\n\n"
        "data: [DONE]\n\n";
    for (size_t i = 0; i < first.size(); i += 7) {
        require(accumulator.feed(first.substr(i, 7), events, error), error);
    }
    require(events.size() == 1 && events[0].at("type") == "text_delta"
            && events[0].at("text") == "Checking ",
            "text delta was not emitted from fragmented SSE input");
    for (size_t i = 0; i < second.size(); i += 5) {
        require(accumulator.feed(second.substr(i, 5), events, error), error);
    }
    require(events.size() == 3, "Tool-call batch and round completion were not emitted");
    require(events[1].at("type") == "tool_calls", "complete Tool-call batch event missing");
    const json & calls = events[1].at("tool_calls");
    require(calls.size() == 1 && calls[0].at("id") == "call-1"
            && calls[0].at("function").at("name") == "lookup_weather"
            && calls[0].at("function").at("arguments").at("city") == "Lisbon",
            "fragmented Tool-call fields or JSON arguments were not reassembled");
    require(events[2].at("type") == "round_complete"
            && events[2].at("finish_reason") == "tool_calls",
            "round completion event was not preserved");
}

void test_sse_accumulator_emits_reasoning_and_text_in_order() {
    server_ipc_sse_accumulator accumulator;
    std::vector<json> events;
    std::string error;
    const std::string stream =
        R"(data: {"choices":[{"delta":{"reasoning_content":"Think","content":"Answer"},"finish_reason":"stop"}]})" "\n\n";
    require(accumulator.feed(stream, events, error), error);
    require(events.size() == 3, "reasoning, text, and round completion events were not emitted");
    require(events[0].at("type") == "reasoning_delta"
            && events[1].at("type") == "text_delta"
            && events[2].at("type") == "round_complete",
            "reasoning and text events were not emitted in stream order");
}

void test_sse_accumulator_preserves_usage_and_timings() {
    server_ipc_sse_accumulator accumulator;
    std::vector<json> events;
    std::string error;
    const std::string stream =
        R"(data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":12,"reasoning_tokens":7,"total_tokens":32},"timings":{"predicted_ms":600,"predicted_per_second":20.0}})" "\n\n";
    require(accumulator.feed(stream, events, error), error);
    require(events.size() == 1 && events[0].at("type") == "round_usage",
            "usage-only stream frame was not preserved");
    require(events[0].at("usage").at("completion_tokens") == 12
            && events[0].at("usage").at("reasoning_tokens") == 7,
            "usage counts were not preserved");
    require(events[0].at("timings").at("predicted_ms") == 600,
            "generation timings were not preserved");
}

void test_sse_accumulator_rejects_invalid_tool_arguments() {
    server_ipc_sse_accumulator accumulator;
    std::vector<json> events;
    std::string error;
    const std::string stream =
        R"(data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call-bad","function":{"name":"bad","arguments":"{not-json"}}]},"finish_reason":"tool_calls"}]})" "\n\n";
    require(!accumulator.feed(stream, events, error),
            "invalid Tool-call JSON arguments were accepted");
    require(error.find("invalid JSON Tool-call arguments") != std::string::npos,
            "invalid Tool-call arguments returned an unrelated parser error");
}

} // namespace

int main() {
    try {
        test_parallel_cancellation_is_request_scoped();
        test_cancellation_before_dispatch_is_retained();
        test_shutdown_drains_active_dispatchers();
        test_client_disconnect_stops_active_dispatchers();
        test_tool_results_are_correlated_and_batch_waits_for_all();
        test_model_turn_streams_final_text_and_one_terminal_response();
        test_historical_summary_provenance_is_pinned_and_preserved_across_revision();
    test_historical_summary_can_replace_compacted_prefix();
        test_canonical_history_summary_source_accepts_unpaired_failed_and_gapped_rows();
        test_canonical_history_summary_revision_reenters_native_route();
        test_model_turn_rejects_invalid_context_source_payloads();
        test_model_turn_waits_for_tool_result_then_continues();
        test_context_revision_rebuilds_route_and_rejects_stale_reply();
        test_context_fail_decision_terminates_and_releases_pinned_source();
        test_context_revision_rejects_modified_current_user_content();
        test_model_turn_shares_token_budgets_and_aggregates_usage_across_tool_rounds();
        test_tool_result_rejects_unknown_and_duplicate_calls();
        test_turn_wait_wakes_on_cancellation();
        test_shutdown_wakes_turn_wait();
        test_context_reply_rejects_mismatches_and_duplicates();
        test_context_cancellation_during_prepare_releases_pinned_source();
        test_context_worker_shutdown_during_prepare_releases_pinned_source();
        test_context_wait_wakes_on_cancellation_and_peer_disconnect();
        test_sse_accumulator_reassembles_fragmented_tool_calls();
        test_sse_accumulator_emits_reasoning_and_text_in_order();
        test_sse_accumulator_preserves_usage_and_timings();
        test_sse_accumulator_rejects_invalid_tool_arguments();
    } catch (const std::exception & e) {
        std::cerr << "test-server-ipc failed: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "test-server-ipc passed" << std::endl;
    return 0;
}

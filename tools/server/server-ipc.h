#pragma once

#include "server-common.h"

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

struct server_context;
struct server_routes;

// Private inherited-descriptor control channel used by betterVRAMd's owned worker.
// This is deliberately separate from server_http_context and exposes no listener.
class server_ipc_context {
public:
    server_ipc_context(int fd, int cancel_fd, server_routes & routes, server_context & ctx_server);
    ~server_ipc_context();

    server_ipc_context(const server_ipc_context &) = delete;
    server_ipc_context & operator=(const server_ipc_context &) = delete;

    bool start();
    bool announce_ready();
    void stop();
    void join();

    // Logical-turn state is registered by the native turn dispatcher. Keeping
    // this API on the IPC context lets the independent reader accept Tool
    // outcomes while a turn dispatcher waits for them.
    bool begin_turn(const std::string & turn_id, uint64_t request_id, std::string & error,
            const std::string & conversation_id = {}, const json & context_source = json());
    bool get_turn_context_source(const std::string & turn_id, std::string & conversation_id,
            json & context_source, std::string & error);
    bool register_tool_calls(const std::string & turn_id, const std::vector<std::string> & tool_call_ids, std::string & error);
    bool wait_for_tool_results(const std::string & turn_id, const std::vector<std::string> & tool_call_ids, std::vector<json> & results, std::string & error);
    void end_turn(const std::string & turn_id);

    enum class context_gate { prepare, validate };
    bool begin_context_operation(uint64_t request_id, const std::string & turn_id,
            const std::string & stage_id, uint64_t stage_sequence,
            uint64_t candidate_revision, context_gate gate, std::string & error);
    bool wait_for_context_reply(uint64_t request_id, const std::string & turn_id,
            const std::string & stage_id, uint64_t stage_sequence,
            uint64_t candidate_revision, context_gate gate, json & reply, std::string & error);

private:
    bool read_frame(json & message);
    bool write_frame(const json & message);
    bool read_exact(void * data, size_t size);
    bool write_exact(const void * data, size_t size);
    bool dispatch(const json & request, json & response);
    bool dispatch_model_turn(const json & request_id, const json & payload, json & response);
    bool peer_closed() const;
    void run();
    void run_control();

    int fd;
    int cancel_fd;
    server_routes & routes;
    server_context & ctx_server;
    std::atomic<bool> stopping = false;
    std::thread thread;
    std::thread control_thread;
    std::mutex write_mutex;
    std::mutex cancellation_mutex;
    struct pending_turn {
        uint64_t request_id = 0;
        std::unordered_map<std::string, std::optional<json>> tool_results;
        std::string conversation_id;
        json context_source;
    };
    std::mutex turn_mutex;
    std::condition_variable turn_condition;
    std::unordered_map<std::string, pending_turn> pending_turns;
    struct pending_context_operation {
        uint64_t request_id = 0;
        std::string turn_id;
        std::string stage_id;
        uint64_t stage_sequence = 0;
        uint64_t candidate_revision = 0;
        context_gate gate = context_gate::prepare;
        std::optional<json> reply;
        bool consumed = false;
    };
    std::mutex context_mutex;
    std::condition_variable context_condition;
    std::unordered_map<uint64_t, std::unordered_map<std::string, pending_context_operation>> pending_context_operations;
    std::unordered_set<uint64_t> cancelled_request_ids;
    std::unordered_set<uint64_t> active_request_ids;
    std::mutex active_mutex;
    std::condition_variable active_condition;
    size_t active_requests = 0;
    bool started = false;
    std::atomic<bool> ready_announced = false;
};

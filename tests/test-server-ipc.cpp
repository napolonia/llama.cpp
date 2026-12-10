#include "server-context.h"
#include "server-ipc.h"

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

} // namespace

int main() {
    try {
        test_parallel_cancellation_is_request_scoped();
        test_cancellation_before_dispatch_is_retained();
        test_shutdown_drains_active_dispatchers();
        test_client_disconnect_stops_active_dispatchers();
    } catch (const std::exception & e) {
        std::cerr << "test-server-ipc failed: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "test-server-ipc passed" << std::endl;
    return 0;
}

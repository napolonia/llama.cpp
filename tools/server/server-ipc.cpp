#include "server-ipc.h"

#include "server-context.h"
#include "server-http.h"
#include "server-common.h"

#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <string>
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
    if (value.is_number_unsigned()) {
        return value.get<uint64_t>() > 0
            && value.get<uint64_t>() <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    }
    return value.is_number_integer() && value.get<int64_t>() > 0;
}
}

server_ipc_context::server_ipc_context(int fd_, server_routes & routes_, server_context & ctx_server_)
    : fd(fd_), routes(routes_), ctx_server(ctx_server_) {
}

server_ipc_context::~server_ipc_context() {
    stop();
    join();
}

bool server_ipc_context::start() {
#ifdef _WIN32
    SRV_ERR("%s", "betterVRAMd inherited-descriptor IPC is only supported on POSIX platforms\n");
    return false;
#else
    if (fd < 0 || started) {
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

    try {
        thread = std::thread([this]() { run(); });
    } catch (const std::exception & e) {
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
    if (stopping.exchange(true)) {
        return;
    }
#ifndef _WIN32
    if (fd >= 0) {
        shutdown(fd, SHUT_RDWR);
    }
#endif
}

void server_ipc_context::join() {
    if (thread.joinable()) {
        thread.join();
    }
#ifndef _WIN32
    if (fd >= 0) {
        close(fd);
        fd = -1;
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

    message = json::parse(body, nullptr, false);
    return !message.is_discarded() && message.is_object();
}

bool server_ipc_context::write_frame(const json & message) {
    std::string body;
    try {
        body = message.dump(-1, ' ', false, json::error_handler_t::replace);
    } catch (const std::exception & e) {
        SRV_ERR("failed to serialize betterVRAMd IPC message: %s\n", e.what());
        return false;
    }
    if (body.empty() || body.size() > IPC_MAX_FRAME_BYTES) {
        SRV_ERR("betterVRAMd IPC response exceeds the maximum frame size\n");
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

    server_http_context::handler_t handler;
    std::string path;
    if (command == "completion") {
        if (payload.contains("stream")
                && (!payload["stream"].is_boolean() || payload["stream"].get<bool>())) {
            response = ipc_error("streaming_unsupported", "Worker IPC protocol v1 supports non-streaming completion only.");
            response["id"] = request_id;
            return true;
        }
        handler = routes.post_completions;
        path = "/completion";
    } else if (command == "apply_template") {
        handler = routes.post_apply_template;
        path = "/apply-template";
    } else if (command == "tokenize") {
        handler = routes.post_tokenize;
        path = "/tokenize";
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

    std::function<bool()> should_stop = [this]() {
        return stopping.load() || peer_closed();
    };
    server_http_req http_request {
        {},
        {},
        path,
        "",
        payload.dump(),
        {},
        should_stop,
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
        http_response->on_complete();
        response = ipc_error("streaming_unsupported", "Worker IPC protocol v1 does not support streaming responses.");
        response["id"] = request_id;
        return true;
    }

    const int status = http_response->status;
    const std::string body = http_response->data;
    http_response->on_complete();
    http_response.reset();

    if (should_stop()) {
        return false;
    }

    const json body_json = json::parse(body, nullptr, false);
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

    response = {
        {"version", IPC_PROTOCOL_VERSION},
        {"id", request_id},
        {"ok", true},
        {"result", body_json},
    };
    return true;
}

void server_ipc_context::run() {
#ifndef _WIN32
    while (!stopping.load()) {
        json request;
        if (!read_frame(request)) {
            break;
        }
        json response;
        const bool keep_running = dispatch(request, response);
        if (!response.is_null() && !write_frame(response)) {
            break;
        }
        if (!keep_running) {
            break;
        }
    }
#endif
    stopping.store(true);
    if (ready_announced.load()) {
        ctx_server.terminate();
    }
}

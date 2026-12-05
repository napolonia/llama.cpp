#pragma once

#include "server-common.h"

#include <atomic>
#include <cstddef>
#include <thread>

struct server_context;
struct server_routes;

// Private inherited-descriptor control channel used by betterVRAMd's owned worker.
// This is deliberately separate from server_http_context and exposes no listener.
class server_ipc_context {
public:
    server_ipc_context(int fd, server_routes & routes, server_context & ctx_server);
    ~server_ipc_context();

    server_ipc_context(const server_ipc_context &) = delete;
    server_ipc_context & operator=(const server_ipc_context &) = delete;

    bool start();
    bool announce_ready();
    void stop();
    void join();

private:
    bool read_frame(json & message);
    bool write_frame(const json & message);
    bool read_exact(void * data, size_t size);
    bool write_exact(const void * data, size_t size);
    bool dispatch(const json & request, json & response);
    bool peer_closed() const;
    void run();

    int fd;
    server_routes & routes;
    server_context & ctx_server;
    std::atomic<bool> stopping = false;
    std::thread thread;
    bool started = false;
    std::atomic<bool> ready_announced = false;
};

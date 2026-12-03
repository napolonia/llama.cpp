#pragma once

#include <cstddef>
#include <limits>
#include <vector>

namespace llama_model_vmm_detail {

enum class wake_failure_reason {
    none,
    buffer_wake,
    backup_size_overflow,
    backup_preflight,
    reconciliation,
};

template<typename Buffer, typename Rollback>
bool rollback_all(const std::vector<Buffer> & buffers, Rollback rollback) {
    bool success = true;
    for (const Buffer & buffer : buffers) {
        if (!rollback(buffer)) {
            success = false;
        }
    }
    return success;
}

template<typename Buffer, typename Prepare, typename Rollback>
bool prepare_all(
        const std::vector<Buffer> & buffers,
        Prepare prepare,
        Rollback rollback,
        bool * rollback_ok = nullptr) {
    for (const Buffer & buffer : buffers) {
        if (!prepare(buffer)) {
            const bool restored = rollback_all(buffers, rollback);
            if (rollback_ok) {
                *rollback_ok = restored;
            }
            return false;
        }
    }
    if (rollback_ok) {
        *rollback_ok = true;
    }
    return true;
}

template<typename Buffer, typename Commit, typename Rollback>
bool commit_all(
        const std::vector<Buffer> & buffers,
        Commit commit,
        Rollback rollback,
        bool * rollback_ok = nullptr) {
    for (const Buffer & buffer : buffers) {
        if (!commit(buffer)) {
            const bool restored = rollback_all(buffers, rollback);
            if (rollback_ok) {
                *rollback_ok = restored;
            }
            return false;
        }
    }
    if (rollback_ok) {
        *rollback_ok = true;
    }
    return true;
}

template<typename Buffer, typename Wake, typename WakeRetryable,
         typename BufferSize, typename CanBackup, typename Prepare,
         typename Commit, typename Rollback>
bool wake_all(
        const std::vector<Buffer> & buffers,
        Wake wake,
        WakeRetryable wake_retryable,
        BufferSize buffer_size,
        CanBackup can_backup,
        Prepare prepare,
        Commit commit,
        Rollback rollback,
        bool * retryable,
        wake_failure_reason * failure_reason = nullptr) {
    if (retryable) {
        *retryable = false;
    }
    if (failure_reason) {
        *failure_reason = wake_failure_reason::none;
    }

    std::vector<Buffer> awakened;
    awakened.reserve(buffers.size());

    for (const Buffer & buffer : buffers) {
        if (wake(buffer)) {
            awakened.push_back(buffer);
            continue;
        }

        bool retryable_failure = wake_retryable(buffer);
        bool prepared = true;
        size_t rollback_backup_bytes = 0;

        for (const Buffer & restored : awakened) {
            const size_t size = buffer_size(restored);
            if (size > std::numeric_limits<size_t>::max() - rollback_backup_bytes) {
                prepared = false;
                if (failure_reason) {
                    *failure_reason = wake_failure_reason::backup_size_overflow;
                }
                break;
            }
            rollback_backup_bytes += size;
        }

        if (prepared && rollback_backup_bytes > 0 && !can_backup(rollback_backup_bytes)) {
            prepared = false;
            if (failure_reason) {
                *failure_reason = wake_failure_reason::backup_preflight;
            }
        }

        if (prepared) {
            for (const Buffer & restored : awakened) {
                if (!prepare(restored)) {
                    prepared = false;
                    break;
                }
            }
        }

        if (prepared) {
            for (const Buffer & restored : awakened) {
                if (!commit(restored)) {
                    prepared = false;
                    break;
                }
            }
        }

        if (!prepared) {
            const bool rollback_ok = rollback_all(awakened, rollback);
            if (!rollback_ok) {
                retryable_failure = false;
                if (failure_reason) {
                    *failure_reason = wake_failure_reason::reconciliation;
                }
            }
        }

        if (retryable) {
            *retryable = retryable_failure;
        }
        if (failure_reason && *failure_reason == wake_failure_reason::none) {
            *failure_reason = wake_failure_reason::buffer_wake;
        }
        return false;
    }

    return true;
}

} // namespace llama_model_vmm_detail

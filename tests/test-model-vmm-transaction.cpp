#include "llama-model-vmm.h"

#include <cstdio>
#include <limits>
#include <vector>

struct fake_buffer {
    bool mapped = true;
    bool sleeping = false;
    bool prepared = false;
    bool failed = false;
    bool fail_prepare = false;
    bool fail_commit = false;
    bool fail_wake = false;
    bool retryable = true;
    bool fail_rollback = false;
    size_t size = 64;
};

using buffer_list = std::vector<fake_buffer *>;

static buffer_list handles(std::vector<fake_buffer> & storage) {
    buffer_list result;
    for (auto & buffer : storage) result.push_back(&buffer);
    return result;
}

static bool expect(bool condition, const char * message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        return false;
    }
    return true;
}

static bool prepare(fake_buffer * b) {
    if (b->fail_prepare || !b->mapped || b->sleeping || b->prepared || b->failed) {
        return false;
    }
    b->prepared = true;
    return true;
}

static bool commit(fake_buffer * b) {
    if (b->fail_commit || !b->prepared || !b->mapped) {
        return false;
    }
    b->mapped = false;
    b->sleeping = true;
    b->prepared = false;
    return true;
}

static bool rollback(fake_buffer * b) {
    if (b->fail_rollback || b->failed) {
        return false;
    }
    if (b->sleeping) {
        b->mapped = true;
        b->sleeping = false;
    }
    b->prepared = false;
    return true;
}

static bool wake(fake_buffer * b) {
    if (b->fail_wake || b->failed) {
        return false;
    }
    if (b->sleeping) {
        b->mapped = true;
        b->sleeping = false;
    }
    return b->mapped && !b->prepared;
}

static bool all_awake(const buffer_list & buffers) {
    for (const fake_buffer * b : buffers) {
        if (!b->mapped || b->sleeping || b->prepared || b->failed) return false;
    }
    return true;
}

static bool all_sleeping(const buffer_list & buffers) {
    for (const fake_buffer * b : buffers) {
        if (b->mapped || !b->sleeping || b->prepared || b->failed) return false;
    }
    return true;
}

static bool test_prepare_failure_rolls_back_all() {
    std::vector<fake_buffer> storage(3);
    buffer_list buffers = handles(storage);
    storage[1].fail_prepare = true;

    bool rollback_ok = false;
    const bool ok = llama_model_vmm_detail::prepare_all(
        buffers, prepare, rollback, &rollback_ok);
    return expect(!ok, "later prepare failure should fail transaction") &&
           expect(rollback_ok, "prepare failure rollback should succeed") &&
           expect(all_awake(buffers), "prepare failure should leave all buffers awake");
}

static bool test_commit_failure_rolls_back_committed_and_prepared() {
    std::vector<fake_buffer> storage(3);
    buffer_list buffers = handles(storage);
    for (auto & b : storage) b.prepared = true;
    storage[1].fail_commit = true;

    bool rollback_ok = false;
    const bool ok = llama_model_vmm_detail::commit_all(
        buffers, commit, rollback, &rollback_ok);
    return expect(!ok, "later commit failure should fail transaction") &&
           expect(rollback_ok, "commit failure rollback should succeed") &&
           expect(all_awake(buffers), "commit failure should restore every buffer");
}

static bool test_wake_failure_resleeps_earlier_buffers() {
    std::vector<fake_buffer> storage(3);
    buffer_list buffers = handles(storage);
    for (auto & b : storage) { b.mapped = false; b.sleeping = true; }
    storage[2].fail_wake = true;

    bool retryable = false;
    llama_model_vmm_detail::wake_failure_reason reason;
    const bool ok = llama_model_vmm_detail::wake_all(
        buffers,
        wake,
        [](const fake_buffer * b) { return b->retryable; },
        [](const fake_buffer * b) { return b->size; },
        [](size_t) { return true; },
        prepare,
        commit,
        rollback,
        &retryable,
        &reason);
    return expect(!ok, "later wake failure should fail transaction") &&
           expect(retryable, "retryable failed buffer should allow retry") &&
           expect(reason == llama_model_vmm_detail::wake_failure_reason::buffer_wake,
                  "wake failure reason should identify buffer wake") &&
           expect(all_sleeping(buffers), "earlier restored buffers should be re-slept");
}

static bool test_backup_preflight_failure_leaves_restored_awake() {
    std::vector<fake_buffer> storage(2);
    buffer_list buffers = handles(storage);
    for (auto & b : storage) { b.mapped = false; b.sleeping = true; }
    storage[1].fail_wake = true;

    bool retryable = false;
    llama_model_vmm_detail::wake_failure_reason reason;
    const bool ok = llama_model_vmm_detail::wake_all(
        buffers,
        wake,
        [](const fake_buffer * b) { return b->retryable; },
        [](const fake_buffer * b) { return b->size; },
        [](size_t) { return false; },
        prepare,
        commit,
        rollback,
        &retryable,
        &reason);
    return expect(!ok, "preflight failure should fail transaction") &&
           expect(retryable, "valid failed-buffer backup should remain retryable") &&
           expect(reason == llama_model_vmm_detail::wake_failure_reason::backup_preflight,
                  "preflight failure reason should be reported") &&
           expect(storage[0].mapped && !storage[0].sleeping,
                  "preflight failure should leave already-restored buffer awake");
}

static bool test_rebackup_prepare_failure_rolls_back_prepared_buffers() {
    std::vector<fake_buffer> storage(3);
    buffer_list buffers = handles(storage);
    for (auto & b : storage) { b.mapped = false; b.sleeping = true; }
    storage[2].fail_wake = true;
    int prepare_calls = 0;
    auto injected_prepare = [&prepare_calls](fake_buffer * b) {
        if (++prepare_calls == 2) return false;
        return prepare(b);
    };

    bool retryable = false;
    llama_model_vmm_detail::wake_failure_reason reason;
    const bool ok = llama_model_vmm_detail::wake_all(
        buffers,
        wake,
        [](const fake_buffer * b) { return b->retryable; },
        [](const fake_buffer * b) { return b->size; },
        [](size_t) { return true; },
        injected_prepare,
        commit,
        rollback,
        &retryable,
        &reason);
    return expect(!ok, "re-backup prepare failure should fail transaction") &&
           expect(retryable, "successful reconciliation should preserve retryability") &&
           expect(storage[0].mapped && !storage[0].sleeping && !storage[0].prepared &&
                  storage[1].mapped && !storage[1].sleeping && !storage[1].prepared,
                  "prepare failure should leave restored buffers awake and unprepared");
}

static bool test_rebackup_commit_failure_reconciles_partial_sleep() {
    std::vector<fake_buffer> storage(3);
    buffer_list buffers = handles(storage);
    for (auto & b : storage) { b.mapped = false; b.sleeping = true; }
    storage[2].fail_wake = true;
    int commit_calls = 0;
    auto injected_commit = [&commit_calls](fake_buffer * b) {
        if (++commit_calls == 2) return false;
        return commit(b);
    };

    bool retryable = false;
    llama_model_vmm_detail::wake_failure_reason reason;
    const bool ok = llama_model_vmm_detail::wake_all(
        buffers,
        wake,
        [](const fake_buffer * b) { return b->retryable; },
        [](const fake_buffer * b) { return b->size; },
        [](size_t) { return true; },
        prepare,
        injected_commit,
        rollback,
        &retryable,
        &reason);
    return expect(!ok, "re-backup commit failure should fail transaction") &&
           expect(retryable, "successful rollback after partial commit should be retryable") &&
           expect(storage[0].mapped && !storage[0].sleeping && !storage[0].prepared &&
                  storage[1].mapped && !storage[1].sleeping && !storage[1].prepared,
                  "partial re-sleep should be reconciled to awake buffers");
}

static bool test_rollback_failure_is_reported() {
    std::vector<fake_buffer> storage(2);
    buffer_list buffers = handles(storage);
    storage[1].fail_prepare = true;
    storage[0].fail_rollback = true;

    bool rollback_ok = true;
    const bool ok = llama_model_vmm_detail::prepare_all(
        buffers, prepare, rollback, &rollback_ok);
    return expect(!ok, "prepare failure should fail transaction") &&
           expect(!rollback_ok, "failed rollback must be surfaced to caller") &&
           expect(storage[0].prepared, "failed rollback should retain unresolved prepared state");
}

static bool test_backup_size_overflow_disables_rebackup() {
    std::vector<fake_buffer> storage(3);
    buffer_list buffers = handles(storage);
    for (auto & b : storage) { b.mapped = false; b.sleeping = true; }
    storage[0].size = std::numeric_limits<size_t>::max();
    storage[2].fail_wake = true;

    bool retryable = false;
    llama_model_vmm_detail::wake_failure_reason reason;
    const bool ok = llama_model_vmm_detail::wake_all(
        buffers,
        wake,
        [](const fake_buffer * b) { return b->retryable; },
        [](const fake_buffer * b) { return b->size; },
        [](size_t) { return true; },
        prepare,
        commit,
        rollback,
        &retryable,
        &reason);
    return expect(!ok, "later wake failure should fail transaction") &&
           expect(retryable, "successful reconciliation should preserve retryability") &&
           expect(reason == llama_model_vmm_detail::wake_failure_reason::backup_size_overflow,
                  "backup size overflow should be identified") &&
           expect(storage[0].mapped && !storage[0].sleeping,
                  "overflow should leave previously restored buffers awake");
}

static bool test_reconciliation_failure_disables_retry() {
    std::vector<fake_buffer> storage(2);
    buffer_list buffers = handles(storage);
    for (auto & b : storage) { b.mapped = false; b.sleeping = true; }
    storage[1].fail_wake = true;
    storage[0].fail_rollback = true;

    bool retryable = true;
    llama_model_vmm_detail::wake_failure_reason reason;
    const bool ok = llama_model_vmm_detail::wake_all(
        buffers,
        wake,
        [](const fake_buffer * b) { return b->retryable; },
        [](const fake_buffer * b) { return b->size; },
        [](size_t) { return false; },
        prepare,
        commit,
        rollback,
        &retryable,
        &reason);
    return expect(!ok, "failed reconciliation should fail transaction") &&
           expect(!retryable, "failed reconciliation must disable retry") &&
           expect(reason == llama_model_vmm_detail::wake_failure_reason::reconciliation,
                  "reconciliation failure reason should be reported");
}

int main() {
    if (!test_prepare_failure_rolls_back_all()) return 1;
    if (!test_commit_failure_rolls_back_committed_and_prepared()) return 1;
    if (!test_wake_failure_resleeps_earlier_buffers()) return 1;
    if (!test_backup_preflight_failure_leaves_restored_awake()) return 1;
    if (!test_rebackup_prepare_failure_rolls_back_prepared_buffers()) return 1;
    if (!test_rebackup_commit_failure_reconciles_partial_sleep()) return 1;
    if (!test_rollback_failure_is_reported()) return 1;
    if (!test_backup_size_overflow_disables_rebackup()) return 1;
    if (!test_reconciliation_failure_disables_retry()) return 1;
    std::fprintf(stderr, "PASS: multi-buffer VMM model transaction scenarios\n");
    return 0;
}

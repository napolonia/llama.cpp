# betterVRAMd VMM integration

This directory documents the custom llama.cpp fork work that supports betterVRAMd's retained model SLEEP 2.0 / WAKE lifecycle.

**Current branch:** bettervramd-vmm  
**Snapshot:** 2026-12-05, reasoning-capability work in progress

## Documents

- [Architecture](ARCHITECTURE.md) — CUDA VMM buffers, server/context lifecycle, MTMD, IPC, and resource ownership.
- [Development status](DEVELOPMENT_STATUS.md) — implementation maturity, build/test evidence, and hardware acceptance.
- [Development log](DEVELOPMENT_LOG.md) — significant implementation and verification milestones.

The cross-repository development workflow is maintained in [betterVRAMd/docs/WORKFLOW.md](https://github.com/napolonia/betterVRAMd/blob/vmm-sleep-wake/docs/WORKFLOW.md). The shared exploratory backlog is in [betterVRAMd/docs/FUTURE_IDEAS.md](https://github.com/napolonia/betterVRAMd/blob/vmm-sleep-wake/docs/FUTURE_IDEAS.md).

## Repository boundary

This repository owns CUDA VMM implementation, model/context/server lifecycle, MTMD lifecycle, private IPC dispatch, and llama-fit-params changes.

The betterVRAMd repository owns the Python manager, resource admission policy, worker supervision, scheduling, public API, browser/CLI, and cross-project roadmap.

Do not copy the full VMM implementation description into betterVRAMd documentation. Document the integration contract there and keep these low-level details here.

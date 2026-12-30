# ADR 0001: One Incremental Local Monorepo

**Status:** Accepted for the scaffold.

**Context:** The lab teaches ten ordered phases of one system. Separate code per phase would make it harder to follow the same working system as it grows. The existing [lab brief](../../LOCAL_AGENTIC_AI_LAB.md) is the source of truth; a second `SPEC.md` would duplicate it.

**Decision:** Use one API, web app, worker, and shared domain packages. Store learning guides in [phases](../../PHASES.md), separate from production source. Default to Compose-managed stateful services, a native local inference endpoint, explicit provider configuration, and CPU-compatible checks. The spec's hardware-neutral policy takes precedence for training and setup.

**Consequences:** Each phase records an exercise learners can reproduce by running the local stack. API, job, and event contracts evolve in place. Optional training and telemetry services are isolated from core startup.

**Phase 01 operating model:** The [setup CLI](../../phases/01-local-infrastructure/README.md) checks host prerequisites and creates local credentials once. Package installation and model selection remain explicit operator steps. Database lifecycle is independent of Ollama; the read-only health command checks both without starting or changing the model runtime.

**PostgreSQL baseline:** Initialise new labs with the [final schema](../../infra/migrations/0001_baseline.sql) followed by [default data](../../infra/migrations/0002_seed_defaults.sql), not the retired upgrade chain. The only post-creation foreign keys close circular references between records and their active versions. The runner records filenames, skips applied files, and rejects an older ledger instead of attempting an in-place conversion. Future schema changes receive a new versioned migration.

**Apply this decision:** Start from the [root quick start](../../README.md#quick-start) once and run later exercises against that same application. Put process entry points under [apps](../../apps/) and reusable behavior under [packages](../../packages/). Look up configuration and service ownership in [Architecture](../architecture.md), and add procedures to the owning phase and workflow instead of creating parallel app trees.
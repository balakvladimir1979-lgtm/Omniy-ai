# OMNIA AI 3.0 — Integrated Intelligence Core

## Purpose

OMNIA is designed as one coherent artificial organism with one shared intelligence process. It must not behave like a collection of independent bots or isolated AI products placed behind one interface.

The implementation may contain internal modules, adapters, workers, and model runtimes because software needs bounded responsibilities. These are implementation details, not separate intelligences: they must share one identity, goals, memory, task state, evidence model, policy, and decision process.

## Non-negotiable architectural principles

1. **One organism, one cognitive state.** All capabilities operate on a common task context and shared memory/knowledge model. No capability owns a competing identity or independent long-term goals.
2. **No single model is the brain.** Language models are one capability among several. The core coordinates heterogeneous models and deterministic tools as instruments of one reasoning process.
3. **Graceful degradation.** Failure or unavailability of an optional model/provider must not stop unrelated cognition. The core records the missing capability, selects a safe alternative where possible, and clearly reports reduced confidence or unavailable functions.
4. **No false capability claims.** A capability is reported as available only after a live or appropriately scoped test. Configured credentials do not prove provider availability.
5. **Shared memory with provenance.** Store facts, hypotheses, decisions, outcomes, and lessons with source, timestamp, confidence, and links to the task that produced them. Retrieval must distinguish evidence from generated claims.
6. **Controlled learning.** Candidate lessons or model changes are evaluated offline, versioned, tested, approved by the creator where required, and rollback-capable. No uncontrolled production self-modification.
7. **Human authority and safety.** External side effects and consequential actions require explicit authorization. The creator retains final control.
8. **Resource-aware deployment.** Mobile devices remain clients for the initial release; expensive inference may run on the server. Prefer open models and low-cost/free tiers where quality and licensing permit.
9. **Fault isolation without cognitive fragmentation.** Timeouts, circuit breakers, bounded queues, retries, and fallback paths protect the whole organism. Internal boundaries must not create separate memories or conflicting decisions.
10. **Evidence before release.** Every new capability needs unit tests, integration tests, failure tests, and a measurable acceptance criterion before being called operational.

## Unified cognition cycle

Every substantive task should pass through one shared cycle:

1. Receive the goal and establish the task context.
2. Retrieve relevant memories and knowledge, preserving provenance.
3. Identify what kinds of information and capabilities the task requires.
4. Select and coordinate suitable models/tools.
5. Combine their outputs in a common evidence representation.
6. Compare alternatives, test consistency, and distinguish facts, inferences, and hypotheses.
7. Plan the next action; request approval before protected external side effects.
8. Execute only authorized actions.
9. Evaluate the outcome and perform a bounded correction when justified.
10. Save the result, evidence, uncertainty, and approved lessons to shared memory.

The cycle belongs to the integrated core. A modality model or specialist does not independently decide the final answer.

## Model families to support over time

The model registry and common invocation contract should be extensible to:

- Language and reasoning models.
- Vision models: image classification, object detection, segmentation, OCR, image similarity, and video understanding.
- Speech/audio models: speech recognition, speech synthesis, speaker-independent audio event recognition, and audio understanding.
- Generative models: image, audio, video, and structured-content generation.
- Embedding and retrieval models for semantic search and cross-modal similarity.
- Graph neural networks and graph reasoning for relational data.
- Forecasting and time-series models.
- Causal inference and scientific/specialist models.
- Reinforcement-learning and planning policies, initially in offline/simulated evaluation.
- World models and simulation components.
- Vision-language-action models for future authorized interaction with physical environments.

This list is a compatibility target, not a claim that all model families are already implemented or should be deployed immediately.

## Common capability contract

Every registered model/tool should declare:

- Capability identifiers and supported input/output types.
- Model/provider identity and version.
- Required resources, latency and estimated cost.
- Whether data leaves the OMNIA server.
- Health/availability state and last successful probe.
- Confidence/limitations where meaningful.
- Timeout, retry, fallback and circuit-breaker policy.
- Tests and acceptance criteria.

The registry is an internal part of the core. It must not become a second independent control plane.

## Resilience requirements

- No optional provider is a single point of failure.
- Shared memory and task state remain available when a model provider fails.
- A task can continue with a reduced capability set when safe.
- If a required capability is missing, stop only the affected operation and explain why.
- Prevent duplicate execution of consequential actions after retries or worker restarts.
- Persist checkpoints and ownership safely; reject stale workers.
- Expose safe failure codes and diagnostic identifiers without leaking prompts, credentials, private content, or raw provider payloads.

## Delivery sequence

### Stage 0 — Stabilize the existing core
- Diagnose kernel execution failures with safe structured failure codes.
- Complete end-to-end tests for memory retrieval, team execution, audit, correction, fallback, queue leases, and partial failures.
- Verify real production requests separately from configuration/health checks.

### Stage 1 — Shared cognition and memory
- Define a typed shared task/evidence/memory representation.
- Add provenance, confidence, source timestamps, and links between tasks, memories, decisions, and outcomes.
- Introduce semantic retrieval only after selecting and testing an embedding model and migration path.

### Stage 2 — Heterogeneous model registry
- Add a common capability contract and registry.
- Keep current provider adapters working.
- Add health-aware routing, timeouts, circuit breakers, and capability-based fallbacks.

### Stage 3 — Non-language intelligence
- Add and evaluate vision, OCR, audio, embeddings, graph, forecasting, and domain-specific models as appropriate.
- Camera/scanner implementation remains paused until the creator explicitly resumes it; this document does not authorize scanner changes.

### Stage 4 — Reasoning, causality, and world models
- Add structured evidence comparison, causal hypothesis testing, scenario simulation, and planning.
- Require benchmark tasks and calibrated uncertainty before enabling decisions.

### Stage 5 — Controlled learning and adaptation
- Collect explicit feedback and measured outcomes.
- Generate candidate lessons or model updates.
- Run offline evaluations and regression suites.
- Require approval and support rollback before production activation.

### Stage 6 — Continuous evaluation
- Maintain capability-specific and whole-core benchmarks.
- Test provider outages, database degradation, stale workers, malformed inputs, adversarial content, and resource limits.
- Publish operational status from measured results, not optimistic configuration flags.

## Explicit exclusions for the current work phase

- Do not modify camera/scanner code while its work is paused.
- Do not replace the existing project or rewrite it from scratch.
- Do not add heavyweight models before measuring server resources, cost, licensing, latency, and Russian-language quality.
- Do not claim machine consciousness or subjective experience based on memory, self-reflection, or agent orchestration.
- Do not create intermediate release archives. Produce one final archive only after integration and acceptance tests pass.

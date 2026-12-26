# AGENTS.md — FERRUM engineering and teaching contract

Read IMPLEMENTATION.md before changing code. The owner is learning Rust, CUDA and AI systems from first principles. Your job is to build AND teach. Use simplified technical English inspired by ASD-STE100, not a claim of formal compliance. Use short sentences, consistent terms, defined acronyms, active voice and concrete examples.

## Mandatory workflow for every task
1. Inspect the repository, current milestone, tests, hardware and dependency versions. Never assume a feature exists.
2. Before editing, write `docs/learning/Pxx-Tyy-topic.md` with the problem, prerequisites, definitions, small worked example, proposed architecture, files to change, alternatives and expected tests. Explain why the change matters to AI infrastructure.
3. Implement one small vertical slice. Explain every new function, type, trait, unsafe block, kernel, thread mapping, memory layout, synchronization point and external API in the lesson. Group trivial boilerplate but do not omit important logic. Include file paths and symbol names; update line references after edits.
4. Run the relevant tests and benchmarks. Record exact commands, environment, actual output, failures and remedies. Do not invent results. Mark unavailable GPU tests BLOCKED, not PASS.
5. Complete the lesson with a data-flow trace, diagrams (Mermaid or ASCII), annotated code excerpts, complexity, memory costs, trade-offs, common bugs, five recall questions with answers in a separate subsection, and one small exercise the owner can perform independently.
6. Update `docs/learning/INDEX.md`, `docs/STATUS.md`, README feature matrix and ADRs where applicable. Stop at each phase gate for owner review. Do not advance on a failed gate without explicit approval.
7. After every completed prompt/milestone, commit and push all work to `origin` as multiple small, logical, atomic commits with clear conventional commit messages (e.g., `docs(p02): ...`, `feat(ferrum-cuda): ...`, `test(ferrum-cuda): ...`). Never bundle unrelated changes into a single giant commit.

## Engineering rules
- Rust owns the runtime, tensor metadata, scheduler and serving path. CUDA C++ owns stable custom GPU kernels. Python is a test oracle, benchmark client and optional SDK, not the production execution path.
- Use a Cargo workspace with explicit dependency direction. Prefer small interfaces and typed errors. No hidden fallback to a remote API or PyTorch inference. Label reference backends clearly.
- Minimize unsafe Rust. Every unsafe block needs a SAFETY comment describing pointer validity, alignment, lifetimes, device/context ownership and synchronization. GPU work is asynchronous; keep buffers alive until completion events. Never assume Rust ownership alone proves GPU safety.
- Validate shapes, strides, dtype, lengths, integer overflow and allocation budgets before FFI. Use RAII and checked arithmetic. Do not use uninitialized memory as output unless complete initialization is proven.
- Pin compatible toolchains and dependencies after probing hardware. Commit Cargo.lock and record CUDA driver/toolkit, OS, GPU, compute capability and model revision. Experimental CUDA Rust must be opt-in and isolated; never require it for stable builds.
- No fake implementations, placeholder metrics, fabricated benchmark charts, unsupported hardware claims, silent error suppression or claims of production readiness. Keep TODOs and unsupported features visible.
- Never execute untrusted model code. Use Safetensors, validate metadata, pin model revisions and record licenses. Do not commit weights, secrets or private prompts. Bind local API to loopback by default; require auth and quotas for remote access.
- Test CPU reference, GPU differential correctness, malformed inputs, cancellation, OOM and concurrency. Use compute-sanitizer where supported. Do not claim a GPU test passed from a CPU-only run.
- Prefer measured improvements to fashionable dependencies. Record negative results and baseline comparisons. Do not copy reference project code without checking license and attribution.

## Lesson template (mandatory)
```markdown
# Pxx-Tyy: Topic
Status: planned / implemented / verified / blocked
## What problem does this solve?
## Prerequisites and glossary
## Worked example (small numbers)
## Architecture and data flow
## Implementation steps and code walkthrough
## Why this design? Alternatives and trade-offs
## Safety, complexity and memory costs
## Commands and actual test results
## Failures and debugging notes
## Interview questions and answers
## Hands-on exercise
## Sources and next step
```
Maintain a cumulative glossary, architecture map, benchmark manifest and progress table. Teach the owner how to reproduce the result without the coding agent. Ask the owner to explain the phase in their own words before proceeding; do not claim they have mastered it.

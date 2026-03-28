# ML Pipeline Optimizer Auditors

**9 specialized AI agents for ML/DL pipeline speed & memory optimization.**

Works with **GitHub Copilot** (VS Code) and **Claude Code** — any environment that supports `.agent.md` files.

## What This Is

A collection of 8 focused optimization auditor agents + 1 orchestrator that systematically find performance bottlenecks and optimization opportunities in ML training and inference pipelines. Each agent specializes in one class of optimization and encodes expert knowledge about profiling, hardware utilization, and quality-risk tradeoffs.

These are not generic performance tips — they understand ML-specific patterns like denoising loop cost structure, activation memory pressure, distributed gradient synchronization overhead, and the quality risks of precision changes in diffusion models.

> **Looking for bug detection?** See the companion project: [ml-pipeline-auto-auditor](https://github.com/aogavrilov/ml-pipeline-auto-auditor) — 17 agents for finding silent bugs in ML pipelines.

## Auditors

| Agent | Finds | Key checks |
|-------|-------|------------|
| **Orchestrator** | Coordinates all auditors, resolves conflicts, builds roadmap | 6-phase workflow, conflict resolution, prioritization |
| Profiling | Wall-clock breakdown, GPU utilization, idle time, FLOPs | 14 training stages, 8 inference stages, occupancy |
| Algorithmic-Cost | Redundant computation, expensive ops, sampler waste | Forward pass budget, diffusion decision tree, cost ratios |
| Kernel/Runtime | bf16/fp16, FlashAttention, torch.compile, CUDA Graphs | 7 check categories, 12-point Runtime Readiness Checklist |
| Memory/Bandwidth | Activation memory, tensor copies, H2D traffic, fragmentation | 8 categories, memory budget estimation, tensor size formulas |
| Distributed-Systems | Multi-GPU scaling, NCCL overhead, sharding, comm overlap | 9 categories, parallelism decision framework, scaling formulas |
| Data/IO | DataLoader stalls, decode cost, caching, storage bottlenecks | 8 categories, caching decision tree, GPU starvation detection |
| Serving/Pipeline | E2E latency, queueing, batching, pre/postprocessing, cold start | 9 categories, latency decomposition, 12 serving metrics |
| Quality-Risk | Risk assessment for ALL proposed optimizations | 4-tier taxonomy, 10 risk types, experiment plans |

**Covers: training throughput, inference latency, memory optimization, distributed scaling, data pipeline, serving, and quality-risk assessment.**

## Architecture

```
┌─────────────────────────────────────────┐
│       Optimization Audit Orchestrator    │
│  (routing, synthesis, conflict resolution│
│   prioritization, roadmap)               │
└─────────┬───────────────────────────────┘
          │ delegates to
          ▼
┌─────────────────┐  ┌──────────────────┐  ┌─────────────────┐
│ Profiling Agent  │  │ Algorithmic-Cost │  │ Kernel/Runtime  │
│ (runs FIRST)     │  │ Agent            │  │ Agent           │
└─────────────────┘  └──────────────────┘  └─────────────────┘
┌─────────────────┐  ┌──────────────────┐  ┌─────────────────┐
│ Memory/Bandwidth │  │ Distributed-Sys  │  │ Data/IO Agent   │
│ Agent            │  │ Agent            │  │                 │
└─────────────────┘  └──────────────────┘  └─────────────────┘
┌─────────────────┐  ┌──────────────────┐
│ Serving/Pipeline │  │ Quality-Risk     │
│ Agent            │  │ Agent (LAST)     │
└─────────────────┘  └──────────────────┘
```

**Profiling always runs first** (establishes baseline).
**Quality-Risk always runs last** (assesses all proposed changes).

## Installation

### Quick Install (all auditors)

```bash
git clone https://github.com/aogavrilov/ml-pipeline-optimizer-auditor.git
cd ml-pipeline-optimizer-auditor
./install.sh /path/to/your-ml-project
```

### Selective Install

```bash
# Only profiling + kernel + quality-risk (quick check)
./install.sh -s profiling-optimization,kernel-runtime,quality-risk .

# Training optimization focus
./install.sh -s profiling-optimization,algorithmic-cost,kernel-runtime,memory-bandwidth,distributed-systems,data-io,quality-risk .

# Inference/serving focus
./install.sh -s profiling-optimization,kernel-runtime,serving-pipeline,quality-risk .
```

### npx (no clone needed)

```bash
npx ml-pipeline-optimizer-auditor install .
npx ml-pipeline-optimizer-auditor install -s profiling-optimization,kernel-runtime .
```

### Manual Install

```bash
mkdir -p /path/to/project/.github/agents
cp agents/*.agent.md /path/to/project/.github/agents/
```

### Uninstall

```bash
./install.sh --uninstall /path/to/your-ml-project
```

## Usage

After installation, agents appear in VS Code Copilot Chat:

### Full Optimization Audit (recommended)

```
@optimization-audit-orchestrator run full optimization audit of this training pipeline
```

The orchestrator will:
1. **Classify context** — pipeline type, model type, hardware, constraints
2. **Route agents** — select required vs optional auditors for your case
3. **Collect findings** — run each agent on its domain
4. **Resolve conflicts** — deduplicate findings, identify root causes vs symptoms
5. **Prioritize** — rank by expected gain × confidence / (risk × complexity)
6. **Build roadmap** — Quick wins → Engineering improvements → Experiments → Redesigns

### Training Optimization

```
@optimization-audit-orchestrator optimize training throughput
@profiling-optimization-auditor profile this training pipeline — where is time spent?
@algorithmic-cost-auditor find redundant computation in training
@memory-bandwidth-auditor can I increase batch size?
@distributed-systems-auditor why doesn't my training scale to 8 GPUs?
```

### Inference Optimization

```
@optimization-audit-orchestrator optimize inference latency
@kernel-runtime-auditor what runtime optimizations am I missing?
@serving-pipeline-auditor decompose my inference latency end-to-end
@quality-risk-auditor is it safe to switch from fp32 to bf16 for inference?
```

### Quality Risk Assessment

```
@quality-risk-auditor assess risk of reducing denoising steps from 50 to 20
@quality-risk-auditor is removing this auxiliary loss safe?
@quality-risk-auditor classify these proposed changes: safe vs conditional vs redesign
```

## How It Works

Each agent follows a consistent pattern:

1. **Principles** — Core rules (no fabricated facts, cite evidence, separate hypothesis from fact)
2. **Check Categories** — Systematic areas to examine (7-9 categories per agent)
3. **grep-based Methodology** — Search patterns for code/config analysis
4. **Structured Output** — Findings, recommendations, risk assessment, final table
5. **Constraints** — What NOT to do (no double-counting gains, no risky changes without noting tradeoffs)

### Example: Kernel/Runtime Auditor

The agent checks whether your model uses `F.scaled_dot_product_attention` (FlashAttention via PyTorch SDPA), whether `torch.compile` is applied, whether precision is bf16 on A100/H100, and whether CUDA Graphs can capture the forward pass. It knows that `torch.compile(mode="max-autotune")` enables CUDA Graphs internally and that dynamic shapes cause recompilation.

### Example: Quality-Risk Auditor

When someone proposes "reduce denoising steps from 50 to 20", this agent classifies it as Tier 2 (Approximation), notes that quality impact depends on the sampler (DPM-Solver++ handles it better than DDIM), estimates medium risk for sample quality, and requires a 1000-sample FID comparison before merge.

### Example: Orchestrator Conflict Resolution

If the Kernel/Runtime agent says "low GPU utilization — need torch.compile" but the Memory/Bandwidth agent says "memory-bound — compute optimization won't help", the orchestrator identifies that these are potentially the same root cause (memory bandwidth saturation, not compute limitation) and recommends memory profiling before applying torch.compile.

## Recommended Audit Sets

| Scenario | Agents |
|----------|--------|
| **Quick check** | Profiling + Kernel/Runtime + Quality-Risk |
| **Training on 1 GPU** | Profiling + Algorithmic-Cost + Kernel/Runtime + Memory/Bandwidth + Data/IO + Quality-Risk |
| **Training on N GPUs** | All except Serving |
| **Inference serving** | Profiling + Kernel/Runtime + Serving/Pipeline + Quality-Risk |
| **Diffusion model** | All agents (diffusion has bottlenecks everywhere) |
| **Memory-limited** | Profiling + Memory/Bandwidth + Kernel/Runtime + Quality-Risk |

## Supported Frameworks

- PyTorch (raw, Lightning, HuggingFace)
- Diffusion pipelines (any architecture: U-Net, DiT, etc.)
- Distributed: DDP, FSDP, DeepSpeed
- Serving: FastAPI, Triton, TorchServe, vLLM, or custom
- Configs: Hydra/OmegaConf, YAML, Python configs

## Requirements

- VS Code with GitHub Copilot (Chat) — or any tool that reads `.agent.md` files
- No dependencies, no runtime, no API keys — agents are plain Markdown

## Customization

Each `.agent.md` file is self-contained Markdown. You can:

- **Edit check categories** to match your domain
- **Add grep patterns** for your custom modules
- **Adjust thresholds** (e.g., what counts as "high memory pressure")
- **Remove agents** you don't need

## Companion Project

| Project | Purpose | Link |
|---------|---------|------|
| **ml-pipeline-auto-auditor** | Bug detection (17 agents) | [GitHub](https://github.com/aogavrilov/ml-pipeline-auto-auditor) |
| **ml-pipeline-optimizer-auditor** | Speed & memory optimization (9 agents) | This repo |

Install both for comprehensive pipeline health:

```bash
# Bug detection
npx ml-pipeline-auto-auditor install .

# Optimization
npx ml-pipeline-optimizer-auditor install .
```

## Contributing

PRs welcome. To add a new auditor:

1. Create `agents/your-auditor-name.agent.md` following the existing pattern
2. Add it to the orchestrator's sub-agent registry
3. Update this README

Each auditor should have: YAML frontmatter (description, name, tools), principles, check categories, methodology with grep commands, structured output format, and constraints.

## License

MIT

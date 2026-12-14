# HiRS-Agent

### A Hierarchical Multi-Agent System for Reliable Long-Horizon Remote Sensing Task Solving

**ACM Multimedia 2026 (MM '26)** · [Paper](https://doi.org/10.1145/3767308.3835311)

[Boyang Mu](https://orcid.org/0009-0008-1854-714X)<sup>1</sup>, [Zhiwei Wei](https://orcid.org/0000-0002-3494-3686)<sup>2</sup>, [Mugen Peng](https://orcid.org/0000-0002-4755-7231)<sup>1</sup>, [Wenjia Xu](https://orcid.org/0000-0002-1425-4162)<sup>1,*</sup>

<sup>1</sup>Beijing University of Posts and Telecommunications · <sup>2</sup>Hunan Normal University · <sup>*</sup>Corresponding author

[Method](#method) · [Quick Start](#quick-start) · [Repository Layout](#repository-layout) · [Paper Results](#paper-results) · [Citation](#citation)

![Overview of the remote sensing workflow and the HiRS-Agent approach](https://raw.githubusercontent.com/IntelliSensing/HiRS-Agent/main/assets/hirs-agent-overview.png)

## Overview

HiRS-Agent tackles multi-step remote sensing tasks in which one result becomes the input to the next stage. For example, estimating changes in inundated area can require choosing the correct spectral bands, generating a water mask, and comparing area statistics across dates. Each stage imposes different input requirements, and an incorrect band or mask can affect the final estimate.

The paper identifies three challenges in monolithic agents. Generic workflows leave dependencies implicit, general-purpose language models lack some of the domain knowledge needed to choose algorithms and inputs, and limited intermediate verification allows early errors to propagate. HiRS-Agent addresses these challenges through a Manager-Specialist hierarchy, task-aligned tool services, and verification-guided control.

## Method

![HiRS-Agent architecture with the Manager Layer, Specialist Layer, MCP services, and training stages](https://raw.githubusercontent.com/IntelliSensing/HiRS-Agent/main/assets/hirs-agent-architecture.png)

### Manager and Specialists

The paper's Orchestrator Agent (OA) decomposes the task, routes subgoals to specialists, and keeps a history of tool calls, outputs, and intermediate evidence. Its step-level verifier checks schema validity, progress toward the subgoal, and physical, spectral, or statistical constraints. A `PASS` supports continuing the workflow, `UNCERTAIN` prompts a cross-check, and `FAIL` can trigger argument repair, rerouting, or replanning.

Each specialist focuses on a different stage of remote sensing analysis. This repository exposes their tools through three dedicated local MCP services.

| Specialist | Registered tools | Typical work |
| --- | ---: | --- |
| Surface Parsing Agent (SPA) | 42 | Compute spectral indices, generate masks and regions of interest, and interpret optical or SAR imagery. |
| Physical Retrieval Agent (PRA) | 18 | Retrieve physical quantities such as land surface temperature, sea ice concentration, and turbidity. Look up index formulas and retrieval requirements. |
| Statistical Analytics Agent (SAA) | 60 | Aggregate raster measurements, estimate trends, and compare spatial or temporal statistics. |

The inference code implements shared-model routing, specialist tool calls, bounded retries on tool errors, and evidence-based final responses. The workflow writes a structured JSON trace for inspection. Model-backed perception tools require a configured vision provider. [Tool inventory](docs/tools.md) · [Vision provider setup](docs/perception-provider.md)

### Training in the Paper

**Expert-to-Workflow Alignment Tuning** first teaches remote sensing concepts from a taxonomy of domain knowledge, then aligns natural-language requests with executable processing steps. **Verification-Guided Hierarchical Reinforcement Learning (VG-HRL)** trains the shared backbone with trajectory-level coordination rewards for the manager and step-level tool-use rewards for specialists.

<p align="center">
  <img src="https://raw.githubusercontent.com/IntelliSensing/HiRS-Agent/main/assets/expert-tuning-knowledge.png" alt="Expert knowledge supervision" width="31%">
  <img src="https://raw.githubusercontent.com/IntelliSensing/HiRS-Agent/main/assets/expert-tuning-workflow.png" alt="Workflow alignment supervision" width="31%">
  <img src="https://raw.githubusercontent.com/IntelliSensing/HiRS-Agent/main/assets/rs-expert-benchmark.png" alt="RS-EXPERT-BENCHMARK statistics" width="28%">
</p>

## Quick Start

### Install

```bash
git clone https://github.com/IntelliSensing/HiRS-Agent.git
cd HiRS-Agent
conda env create -f environment.yml
conda activate hirs-agent
pip install -e .
```

### Connect a Model

Use a running OpenAI-compatible inference endpoint. Set the server URL and the served model name in `configs/runtime.yaml`. Set the environment variable named by `api_key_env` when the endpoint requires authentication.

```yaml
endpoint:
  base_url: http://127.0.0.1:8000/v1
  model: my-model
  api_key_env: OPENAI_API_KEY
```

For local serving, use the model and endpoint setup guide. The examples cover a standalone model and a base model with a LoRA adapter. [Quick-start guide](docs/quickstart.md) · [Configuration](docs/configuration.md) · [Model setup](docs/models.md)

### Run a Query

Put aligned red and near-infrared GeoTIFFs at `scene_001/red.tif` and `scene_001/nir.tif` under your data root. Then run:

```bash
hirs-agent validate
hirs-agent run --data-root /path/to/data \
  --question "Calculate NDVI using scene_001/red.tif and scene_001/nir.tif under the configured data root. Save it as scene_001/ndvi.tif and report its mean."
```

The workflow starts the three MCP services as needed. By default it stores generated rasters in `runtime/outputs/` and JSON traces in `runtime/traces/`. From a source checkout with dependencies installed, `python main.py validate` and `python main.py run` accept the same options as the installed CLI. [Data layout](examples/data-layout.md) · [Python example](examples/run_query.py)

To launch a single MCP server over stdio, run `hirs-agent tools serve SPA`, `hirs-agent tools serve PRA`, or `hirs-agent tools serve SAA`. To run the tests in the Conda environment, use `python -m pytest`.

## Repository Layout

| Path | Contents |
| --- | --- |
| `main.py` | CLI entry point for a source checkout. |
| `src/hirs_agent/agents/` | Supervisor, three specialist agents, role prompts, and the tool-use loop. |
| `src/hirs_agent/workflow/` | LangGraph routing, shared workflow state, and trace recording. |
| `src/hirs_agent/tool_servers/` | The SPA, PRA, and SAA MCP services, shared raster utilities, and perception providers. |
| `configs/` | Inference endpoint, model profiles, MCP services, and provider settings. |
| `docs/`, `examples/`, `tests/` | Usage guides, sample integration, and workflow and tool tests. |

This repository provides the inference implementation. To reproduce the paper's benchmark scores, supply the corresponding model weights, benchmark data, tool backends, and evaluation scripts. Training data and recipes are separate research artifacts.

## Paper Results

The following scores come from the experiments reported in the paper. [ACM paper](https://doi.org/10.1145/3767308.3835311)

### Earth-Bench

| Model | Tool-In-Order AP / IF | Tool-Exact-Match AP / IF | Param-Match AP / IF | Accuracy AP / IF |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 1.32 / 10.89 | 0.00 / 8.63 | 0.00 / 4.21 | 15.73 / 10.08 |
| HiRS-Agent (Qwen3-4B) | 41.10 / 46.34 | 31.67 / 34.64 | 19.54 / 20.81 | 43.95 / 45.56 |
| HiRS-Agent (Qwen3-8B) | 45.94 / 53.10 | 37.50 / 43.98 | 20.82 / 26.83 | 48.39 / 53.62 |

### ThinkGeo

| Model | Inst. | Tool. | Arg. | Ans. | Ans_I |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B | 18.35 | 8.54 | 1.24 | 6.07 | 7.79 |
| HiRS-Agent (Qwen3-4B) | 73.73 | 47.87 | 8.51 | 11.28 | 13.77 |
| Qwen3-8B | 20.98 | 13.36 | 3.26 | 7.67 | 8.68 |
| HiRS-Agent (Qwen3-8B) | 77.97 | 59.57 | 11.70 | 12.09 | 14.75 |

### RS Expertise and General Capability

| Qwen3-4B variant | RS In-Domain | RS Out-Domain | RS Overall | MMLU-Redux | MATH-500 | Multi-IF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 76.43 | 72.42 | 73.35 | 66.57 | 67.80 | 58.35 |
| Prompt | 80.13 | 76.54 | 77.37 | 66.53 | 67.60 | 58.30 |
| Expert-tuning | 95.84 | 85.13 | 87.60 | 66.80 | 66.20 | 55.53 |

## Tool Attribution

HiRS-Agent adapts spectral index, perception, inversion, statistics, and analysis tools from OpenDataLab's Earth-Agent and organizes them into its three specialist services. [Upstream repository](https://github.com/opendatalab/Earth-Agent) · [Upstream MIT license](https://github.com/opendatalab/Earth-Agent/blob/main/LICENSE) · [License notices](LICENSE)

## Citation

```bibtex
@inproceedings{mu2026hirsagent,
  title     = {HiRS-Agent: A Hierarchical Multi-Agent System for Reliable Long-Horizon Remote Sensing Task Solving},
  author    = {Mu, Boyang and Wei, Zhiwei and Peng, Mugen and Xu, Wenjia},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia (MM '26)},
  year      = {2026},
  location  = {Rio de Janeiro, Brazil},
  doi       = {10.1145/3767308.3835311}
}
```

For questions or feedback, open an issue or contact Boyang Mu (muboyang@bupt.edu.cn) or Wenjia Xu (xuwenjia@bupt.edu.cn). [GitHub Issues](https://github.com/IntelliSensing/HiRS-Agent/issues)

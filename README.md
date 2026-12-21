# MIRAGE

**A Methodology and Framework for Measuring the Impacts and Resources of Agentic GPU Execution in software development**

Djoser Simeu, Danilo Carastan-Santos, Laurent Lefevre, Denis Trystram

MIRAGE estimates the environmental impacts of agentic AI workflows running on GPU infrastructures. It runs concurrent [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) instances on SWE-bench issues against self-hosted LLMs, measures GPU power, and combines it with manufacturing impacts extrapolated from existing Life-Cycle Assessment (LCA) data.

Three indicators are reported:

| Key | Indicator | Unit |
|---|---|---|
| `GWP` | Climate change | kg CO2 eq |
| `ADPe` | Resource use, minerals and metals | kg Sb eq |
| `WU` | Water use | m³ |

The scope is limited to the **GPUs used for LLM inference**. CPUs, storage, network, user terminals and tool-execution environments are not included. This is a targeted estimation framework, not a full LCA.

## Method

For an agentic workflow *i* of duration *t_i*:

```text
I = a_GPU(t_i) × F_GPU  +  C_i,GPU × EGM_g × PUE
    └─ manufacturing ─┘    └──────── usage ────────┘
```

- `a_GPU(t_i) = t_i / lifetime(GPU)`, with a 3-year lifetime.
- `F_GPU` is the manufacturing impact of the GPU.
- `C_i,GPU` is the measured GPU energy (kWh).
- `EGM_g` is the impact intensity of the electricity mix (French mix in our study).
- `PUE` is the Power Usage Effectiveness (1.5 in our study).

The nodes used in our study are not water-cooled, so no WUE term is applied.

### Manufacturing transposition model

For a GPU without LCA data, `F_GPU = F_heatsink + F_chip + α`. Each term is a weighted combination of baseline GPUs, weighted according to the normalized Manhattan distance between specifications.

| Component | Specifications used |
|---|---|
| Heatsink | TDP, die area |
| Main chip (core and memory) | die area, transistor density, memory size |
| α (PCB, casing, PoP, …) | TDP, die area, transistor density, memory size |

Baseline data come from [More than Carbon](https://arxiv.org/abs/2509.00093) (Falk et al.) and the ADEME GPU LCA study (Lees-Perasso et al., 2026).

## Pipeline

1. **Manufacturing impact estimation** for each GPU in the configuration.
2. **Inference engine initialization**: one server per GPU, on ports `53100`, `53101`, …
3. **Agentic simulation**: concurrent users are distributed round-robin across GPUs, each solving the configured issues. GPU power is sampled with `nvidia-smi` (`tegrastats` on Jetson).
4. **Evaluation**: the SWE-bench harness (`SWE-bench/SWE-bench_Lite`) checks the patches, then impacts, latencies and success rates are computed.

vLLM is the engine used in the paper. Ollama is also supported.

## Prerequisites

- Linux with at least one NVIDIA GPU
- Docker and the NVIDIA Container Toolkit
- Git
- Internet access to download the images, models and dataset

## Quick start

The `vllm-gguf-plugin` submodule is needed to build the image, so clone recursively:

```bash
git clone --recurse-submodules https://github.com/DjoserKhemSimeu/Sim_LLM_benchmark.git
cd Sim_LLM_benchmark
chmod +x run.sh
./run.sh
```

`run.sh` builds the Docker image and starts the container, which runs:

```bash
python3 main.py --config test.json
```

`main.py` also accepts `--skip-bench` (evaluate existing runs) and `--skip-eval` (run inference only).

Completed iterations are checkpointed, so an interrupted campaign resumes where it stopped.

> The container mounts the host Docker socket (required by the SWE-bench harness) and uses host networking.

## Configuration (`test.json`)

| Field | Description |
|---|---|
| `infra_name`, `description` | Traceability of the experiment |
| `PUE` | Power Usage Effectiveness |
| `SWEbench_issues` | SWE-bench instance IDs to solve |
| `Nb_users` | Concurrency levels |
| `Iteration` | Repetitions per concurrency level |
| `Models` | Models to serve. For GGUF with vLLM: `repo:quant::tokenizer_repo` |
| `Inference_Engine` | `vllm` or `ollama` (default: `ollama`) |
| `Enable_Thinking` | Optional, default `false` |
| `gpus` | Object indexed by GPU ID (`"0"`, `"1"`, …) |

Each GPU entry requires:

| Field | Description |
|---|---|
| `nom` | GPU name |
| `die_area` | Die area (mm²) |
| `tdp` | Thermal Design Power (W) |
| `density` | Transistor density (transistors/mm²) |
| `taille_memoire` | Memory size (GB) |
| `type_memoire` | Memory type |
| `tech_node` | Technology node, as a string |
| `foundry` | Manufacturer |
| `date_sortie` | Release year |
| `fu` | Deployment category label |

Minimal single-GPU example:

```json
{
  "infra_name": "my_node",
  "description": "Single A100 PCIe 80 GB",
  "PUE": 1.5,
  "SWEbench_issues": ["django__django-11099"],
  "Nb_users": [1, 20],
  "Iteration": 10,
  "Models": ["unsloth/Qwen3.8-27B-GGUF:UD-Q8_K_XL::Qwen/Qwen3.8-27B"],
  "Inference_Engine": "vllm",
  "gpus": {
    "0": {
      "nom": "A100 PCIe 80GB",
      "die_area": 826,
      "tdp": 300,
      "density": 65600000,
      "tech_node": "7",
      "type_memoire": "HBM2e",
      "taille_memoire": 80,
      "foundry": "TSMC",
      "date_sortie": "2021",
      "fu": "Large-scale"
    }
  }
}
```

## Reproducing the case study

**Workload:** Qwen 3.8 27B (8-bit, `UD-Q8_K_XL`), 64K-token context, mini-SWE-agent, PUE 1.5.

**Nodes (Grid'5000):**

| Node | GPUs | Memory per GPU | TDP per GPU | Die area | Density |
|---|---|---|---|---|---|
| Chicoree | 4 × H200 NVL | 141 GB | 600 W | 814 mm² | 98.3 M/mm² |
| Ecotaxe | 3 × A100 PCIe | 80 GB | 300 W | 826 mm² | 65.6 M/mm² |
| Sirius | 8 × A100 SXM4 | 40 GB | 400 W | 826 mm² | 65.6 M/mm² |

The provided `test.json` describes the Chicoree node. Adapt the `gpus` object for the others.

**Concurrency:** 1, 20, 40, 60, 80 and 100 users, with 10 iterations each. On Sirius, only 1, 20 and 40 users have 10 iterations, and 60 users has a single one.

**Issues (one per repository):**

```text
astropy__astropy-7746        pydata__xarray-4248
django__django-11099         pylint-dev__pylint-6506
matplotlib__matplotlib-23314 pytest-dev__pytest-5227
mwaskom__seaborn-3407        scikit-learn__scikit-learn-10508
pallets__flask-4045          sphinx-doc__sphinx-7738
psf__requests-1963           sympy__sympy-13177
```

## Outputs

| Path | Content |
|---|---|
| `save_data/` | GPU power traces |
| `agent_env/` | Agent patches and SWE-bench reports |
| `data/manufacturing_impact_summary_mtc.csv` | Manufacturing impacts per GPU |
| `measure/data/` | Impacts, latencies, success rates, checkpoints |
| `images/` | Figures |
| `vllm-server-logs/` | vLLM server logs |
| `hf_cache/` | Cached models and datasets |

## Additional analyses

The paper also defines a Quality of User Satisfaction score:

```text
QoUS-t = 10 × R_success × R_response_time
R_response_time = 1                        if x ≤ t
                = 1 / (1 + log10(x / t))   if x > t
```

Here `x` is the response time and `t = 1800 s`.

The paper's Pareto, uncertainty (Pedigree matrix) and allocation sensitivity (`a_GPU = t / Age(GPU)`) analyses are post-processing steps. They are not part of the automated pipeline.

## Data sources

- [More than Carbon](https://arxiv.org/abs/2509.00093) and the ADEME GPU LCA study: GPU manufacturing
- [ADEME Base Empreinte](https://base-empreinte.ademe.fr/): electricity impacts
- [RTE éCO2mix](https://www.rte-france.com/donnees-publications/eco2mix-donnees-temps-reel/production-electricite-par-filiere): French electricity mix
- [Jin et al., 2019](https://doi.org/10.1016/j.rser.2019.109391): water use of electricity technologies

## Limitations

- Only GPUs are accounted for.
- Manufacturing factors carry high uncertainty, especially for GPUs absent from the baseline data (e.g. H200).
- Electricity and PUE data are not recent (2015 and 2019).

## License

MIT, see [`LICENSE`](LICENSE).

## Citation

If you use MIRAGE in academic work, please cite:

> D. Simeu, D. Carastan-Santos, L. Lefevre, D. Trystram. *MIRAGE: A Methodology and Framework for Measuring the Impacts and Resources of Agentic GPU Execution in software development.*

## Acknowledgements

This research was funded, in whole or in part, by ANR, Grant ANR-25-CE25-2651-02.

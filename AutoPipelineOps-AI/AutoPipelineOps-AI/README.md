# AutoPipelineOps-AI

**Self Healing Hybrid Data Pipelines Using Graph Guided Root Cause Analysis and Service Level Agreement Aware Recovery**

Research reference implementation of the three algorithms in the supplied AutoPipelineOps-AI manuscript. It provides a runnable, closed-loop **simulation**, separate task-specific public-benchmark pipelines, and an isolated HTTP runtime lab. The original 4,760-incident physical corpus, Appendix A configuration, and Section 5 were not supplied; this repository does **not** reproduce or claim the manuscript's reported physical results. See [scope and equation mapping](docs/METHODOLOGY.md) and [verification](docs/VERIFICATION.md).

## Installation

Python 3.10–3.12 recommended. On Ubuntu, Windows (PowerShell), or Colab, install a compatible PyTorch CPU/CUDA build appropriate for your system, then install the package.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e '.[test,benchmarks,tuning]'
python -m pytest -q
```

If using a preconfigured Colab/PyTorch environment, use `python -m pip install -e . --no-deps` only if the required dependencies are already installed. No paid services, cloud credentials, or LLM endpoint is necessary for the default simulation.

## Quick start

```bash
python -m autopipelineops run --config configs/quick.yaml --device auto --out results/quick
```

The quick configuration uses 70 known incidents, 9 unseen incidents, 15 normal-only runs, two epochs and a single seed. The pipeline trains the multimodal model, calibrates adaptive thresholds and RCA confidence on validation runs, learns a recovery policy from training incidents, then freezes it before evaluating validation, held-out test and unseen incidents. The corpus is procedurally generated; the same seed and configuration reproduce the same split and simulated inputs. Timing varies by hardware. One seed cannot support statistical significance or scientific superiority claims.

```bash
# Full manuscript-sized synthetic corpus (4,400 known + 360 unseen; normal-only runs additional)
python -m autopipelineops run --config configs/full.yaml --device cuda --out results/full

# Targeted internal comparisons (matched seeds and run partitions)
python -m autopipelineops ablate --config configs/quick.yaml --methods full,static,no_gat,graph_rca,rule_recovery,dqn,no_sla --out results/ablation

# All 14 implemented configurations, 10 seeds: computationally intensive
python -m autopipelineops ablate --config configs/full.yaml --out results/full_ablation --device cuda

# Validation-only optimization: 50 trials is the manuscript design, not a completed experiment
python -m autopipelineops tune --config configs/quick.yaml --n-trials 50 --out results/tuning

# Measured inference scalability at multiple graph sizes
python -m autopipelineops scale --config configs/quick.yaml --sizes 8,16,32,64,128 --out results/scaling

# Replay a run from a local checkpoint (use a run_id listed in splits.json)
python -m autopipelineops replay --checkpoint results/quick/full/seed_00/checkpoint.pt --run-id known-00001 --out results/replay.json
```

Use `--device cpu` if no GPU is available. The full configuration can require substantial time and RAM: it stores generated telemetry and batched embeddings; the 48 GB RTX A6000 / 128 GB RAM workstation is more suitable than Colab for the complete suite. All commands are independent and write files to the requested output path. Run `python -m autopipelineops --help` for details.

## Core methodology

1. **Algorithm 1**: robust train-only preprocessing, aligned causal windows, dilated TCN–GRU, statistical MLP, log Transformer with attention pooling, weighted GAT, context fusion, variational reconstruction with KL penalty, context-dependent quantile thresholds and joint forecasting heads. Failure labels represent measurable future service failure; the time-to-failure loss masks missing/censored targets.
2. **Algorithm 2**: dynamic directed graph, bounded upstream search, lagged predictive influence, shared-context attenuation, beam-limited propagation paths, semantic prototypes, incident similarity, counterfactual SLA-risk proxy and temperature-calibrated ranking with downstream-symptom penalty.
3. **Algorithm 3**: constrained action masking, multi-output learned recovery utility, recurrence and cost penalties, limited exploration on training incidents, TD updates, historical action priors, bounded attempts/cooldowns, control-plane rollback, sustained SLA validation and frozen held-out policy.

## Public benchmarks

The data are not distributed in this ZIP. Each public benchmark has its own valid task and input schema. No synthetic SLA, recovery, or fault labels are invented for them.

```bash
python -m autopipelineops benchmark hdfs --data /path/to/HDFS.log --labels /path/to/anomaly_label.csv --out results/hdfs
python -m autopipelineops benchmark bgl --data /path/to/BGL.log --out results/bgl
python -m autopipelineops download rcaeval --suite RE2 --system OB --out data/rcaeval
python -m autopipelineops benchmark rcaeval --data data/rcaeval --suite RE2 --horizon 300 --out results/rcaeval
python -m autopipelineops benchmark alibaba --data /path/to/batch_task.csv --horizon 300 --out results/alibaba
```

See [dataset instructions](docs/BENCHMARKS.md). These task-specific models are reference adaptations, not claimed full-model replications or executions of the original published baseline repositories.

## Real local runtime demonstration

```bash
python testbed/run_lab.py --local --fault error --out results/http_lab
python testbed/run_lab.py --local --fault delay --out results/http_delay
```

This runs three separate local HTTP processes (source, transform, sink), performs actual record processing, injects a bounded application fault, identifies a failing/slow service from measured requests, applies an approved reset and validates the output records and SLA over consecutive requests. JSONL telemetry and measured outcomes are saved. It uses a rule-based lab harness, not a trained neural recovery policy. A Docker Compose configuration is provided for the same three-service lab; it was not executed in the build environment because Docker was unavailable. It is not the original Airflow/Kafka/Spark/Flink/HDFS/MinIO hybrid testbed. Do not expose the control endpoints to production or public networks.

```bash
# Linux: set a unique secret (do not commit it)
export LAB_TOKEN="$(python -c 'import secrets; print(secrets.token_hex(16))')"
docker compose -f testbed/docker-compose.yml up --build -d
python testbed/run_lab.py --out results/docker_lab
docker compose -f testbed/docker-compose.yml down
```

## Results

Each trial writes `config.json`, `splits.json`, `checkpoint.pt`, `training.csv`, `policy_training.csv`, `metrics.json`, `diagnoses.json`, `recovery.json`, incident-level CSV files and breakdowns by fault, severity, workload, topology and execution mode. Comparison runs write `trial_metrics.csv`, `aggregate_<method>.csv`, `paired_tests.csv` and figures. Plots export PNG (600 DPI), PDF and SVG. Missing denominators/undefined metrics are JSON `null` or blank CSV cells; they are not zero-imputed. MTTR is reported for successfully confirmed recoveries only, accompanied by the success rate and confirmed count. The observational prevented-violation ratio is distinct from a matched simulated no-action estimate.

`examples/verified_quick/` contains the genuine single-seed smoke-run measurements from the delivered implementation. `examples/verified_http_lab/` contains actual local HTTP test results. Neither is paper-level evidence.

## Repository structure

| Directory / module | Role |
|---|---|
| `configs/` | Quick and full settings |
| `autopipelineops/simulator.py` | Hybrid topology, workload, faults, observation and actions |
| `autopipelineops/data.py` | Run windows, normalization, future targets |
| `autopipelineops/models.py`, `training.py` | Multimodal neural model and calibration |
| `autopipelineops/diagnosis.py` | Graph-guided root-cause ranking |
| `autopipelineops/recovery.py`, `sla.py` | Learned recovery and validation |
| `autopipelineops/evaluation.py`, `experiment.py` | Full run, ablations and statistics |
| `autopipelineops/benchmarks.py` | Public benchmark loaders and task-specific validation |
| `autopipelineops/checkpoint.py`, `research.py` | Replay, tuning and scaling |
| `autopipelineops/plots.py` | Measured-result plots |
| `testbed/` | Isolated HTTP runtime lab |
| `tests/` | Automated functional checks |
| `notebooks/` | Colab execution and visualization |
| `docs/` | Scope, benchmark protocols and verification |

## Reproducibility, interpretation and extensions

The original Section 5 and Appendix Tables A1–A4 are absent. The implementation uses documented defaults for unspecified SLA bounds, horizon, severity settings, scoring weights, action costs and the network model. The quick run is not a tuned final result. It includes poor/failed outcomes, and no result is replaced with the abstract's numerical claims. The graph implementation uses dense attention matrices (quadratic worst-case memory/time with node count); the RCA historical memory uses exact vectorized retrieval. Consequently the paper's claimed sparse graph/ANN complexity is not established by this implementation. Other limitations: fixed eight-node simulated environment with three topology variants, synthetic symptom log vocabulary, simplified observed propagation proxy, no proven causal effect identification, and no exact replication of the eleven published external baselines. See the full methodology mapping for details.

For an exact scientific reproduction, obtain the original corpus, actual SLA profiles, intervention logs, original versions of published baselines, testbed configurations and experiment tables, then execute matching trials and report new measurements. The full-size simulation configuration is not the physical corpus. Use public datasets subject to their original licenses and terms.

## Citation

Cite the associated manuscript and the original dataset publications and software used. No authorship, DOI or journal information has been invented; update `CITATION.cff` after authorship and publication information are confirmed. The included code is research software supplied for the user's project; establish distribution and licensing terms before publishing it publicly.

# AutoPipelineOps-AI

## Self-Healing Hybrid Data Pipelines Using Graph-Guided Root Cause Analysis and Service Level Agreement (SLA)-Aware Recovery

AutoPipelineOps-AI is an intelligent, self-healing framework designed to improve the reliability, monitoring, fault detection, and recovery of hybrid data pipelines. It integrates multimodal telemetry analysis, deep learning, graph-guided root cause analysis, and SLA-aware recovery optimization into a unified pipeline management architecture.

The framework combines TCN-GRU networks, Transformer-based log encoding, Graph Attention Networks (GAT), and reinforcement learning to detect anomalies, forecast potential failures, identify root causes, recommend recovery actions, and continuously improve pipeline reliability.

## Key Features

- **Multimodal Pipeline Monitoring:** Analyzes system metrics, logs, traces, and operational context.
- **Intelligent Anomaly Detection:** Identifies abnormal pipeline behavior using deep learning.
- **Failure Prediction:** Forecasts potential service failures and estimates time-to-failure.
- **Graph-Guided Root Cause Analysis:** Identifies likely failure sources and traces upstream dependencies.
- **SLA-Aware Recovery:** Selects recovery actions based on service-level constraints, recovery costs, and operational conditions.
- **Reinforcement Learning:** Improves recovery decisions using feedback from previous actions.
- **Performance Evaluation:** Provides metrics, comparative analysis, scalability measurements, and visualizations.
- **Real-Time Runtime Demonstration:** Supports isolated HTTP-based pipeline testing with fault injection and recovery validation.
- **Public Benchmark Support:** Includes dedicated evaluation pipelines for HDFS, BGL, RCAEval, and Alibaba datasets.

## System Architecture

The AutoPipelineOps-AI framework consists of three major algorithmic components:

### Algorithm 1: Multimodal Anomaly Detection and Failure Prediction

This component processes multiple sources of pipeline telemetry to identify abnormal behavior and predict potential failures.

Main components:
- Robust data preprocessing and normalization.
- Temporal Convolutional Network (TCN).
- Gated Recurrent Unit (GRU).
- Statistical feature extraction using MLP.
- Transformer-based log representation.
- Graph Attention Network (GAT).
- Multimodal feature fusion.
- Variational reconstruction and anomaly scoring.
- Adaptive threshold calibration.
- Failure forecasting and time-to-failure estimation.

### Algorithm 2: Graph-Guided Root Cause Analysis

This component identifies the most likely root cause of pipeline failures by analyzing service dependencies and failure propagation patterns.

Main components:
- Dynamic directed service dependency graph.
- Upstream dependency analysis.
- Lag-based predictive influence estimation.
- Failure propagation path analysis.
- Semantic log representation.
- Historical incident similarity.
- Counterfactual SLA-risk estimation.
- Root cause ranking and confidence calibration.

### Algorithm 3: SLA-Aware Intelligent Recovery Optimization

This component selects and evaluates recovery actions to minimize service disruption and maintain SLA compliance.

Main components:
- Recovery action selection.
- Action constraint and cost management.
- Reinforcement learning-based recovery utility.
- Temporal Difference (TD) learning.
- Historical recovery information.
- Recovery attempt and cooldown management.
- Rollback mechanisms.
- Post-recovery validation.
- Continuous SLA monitoring.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Neural Networks | TCN, GRU, Transformer |
| Graph Learning | Graph Attention Network (GAT), NetworkX |
| Machine Learning | Scikit-learn |
| Reinforcement Learning | Q-Learning / TD-based learning |
| Data Processing | NumPy, Pandas, SciPy |
| Visualization | Matplotlib |
| Configuration | YAML |
| Testing | Pytest |
| Runtime Environment | HTTP Services, Docker |
| Development Environment | Jupyter Notebook, Google Colab, VS Code |

## Project Structure

```text
AutoPipelineOps-AI/
│
├── autopipelineops/
│   ├── __init__.py
│   ├── __main__.py
│   ├── benchmarks.py
│   ├── checkpoint.py
│   ├── cli.py
│   ├── config.py
│   ├── data.py
│   ├── diagnosis.py
│   ├── evaluation.py
│   ├── experiment.py
│   ├── models.py
│   ├── plots.py
│   ├── recovery.py
│   ├── research.py
│   ├── simulator.py
│   ├── sla.py
│   └── training.py
│
├── configs/
│   ├── quick.yaml
│   └── full.yaml
│
├── docs/
│   ├── BENCHMARKS.md
│   ├── METHODOLOGY.md
│   └── VERIFICATION.md
│
├── examples/
│   ├── verified_http_lab/
│   ├── verified_quick/
│   ├── verified_scaling/
│   ├── environment.json
│   ├── fixture_checks.json
│   ├── unit_tests.log
│   └── verified_replay.json
│
├── notebooks/
│   ├── 01_Quick_Demo.ipynb
│   ├── 02_Model_Training.ipynb
│   ├── 03_Public_Benchmarks.ipynb
│   └── 04_Results_Visualization.ipynb
│
├── testbed/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── README.md
│   ├── run_lab.py
│   └── service.py
│
├── tests/
│   ├── test_benchmarks.py
│   └── test_core.py
│
├── .gitignore
├── CITATION.cff
├── main.py
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Prerequisites

Make sure the following software is installed:

- Python 3.10 or later.
- Git.
- VS Code or Jupyter Notebook.
- Internet connection for installing dependencies.

Python 3.10–3.12 is recommended.

### 2. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AutoPipelineOps-AI
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your actual GitHub repository URL.

### 3. Create a Virtual Environment

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 4. Install Dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the project and its dependencies:

```bash
python -m pip install -e ".[test,benchmarks,tuning]"
```

The project uses PyTorch. Install a compatible CPU or CUDA version depending on your system.

### 5. Verify Installation

Run the automated tests:

```bash
python -m pytest -q
```

## Running the Project

### 1. Quick Execution

Run the default pipeline configuration:

```bash
python -m autopipelineops run --config configs/quick.yaml --device auto --out results/quick
```

This execution performs:
- Data preprocessing.
- Multimodal model training.
- Adaptive threshold calibration.
- Root cause analysis.
- Recovery policy learning.
- Validation and testing.
- Performance measurement.
- Result and visualization generation.

### 2. Full Execution

Run the full configuration:

```bash
python -m autopipelineops run --config configs/full.yaml --device auto --out results/full
```

The full configuration requires more computational resources and execution time.

### 3. Algorithm Comparison

Compare different algorithm configurations:

```bash
python -m autopipelineops ablate --config configs/quick.yaml --methods full,static,no_gat,graph_rca,rule_recovery,dqn,no_sla --out results/ablation
```

### 4. Hyperparameter Optimization

```bash
python -m autopipelineops tune --config configs/quick.yaml --n-trials 50 --out results/tuning
```

### 5. Scalability Evaluation

```bash
python -m autopipelineops scale --config configs/quick.yaml --sizes 8,16,32,64,128 --out results/scaling
```

### 6. Checkpoint Replay

```bash
python -m autopipelineops replay --checkpoint results/quick/full/seed_00/checkpoint.pt --run-id known-00001 --out results/replay.json
```

For systems without GPU support, use:

```bash
--device cpu
```

## Public Benchmark Evaluation

The framework provides separate evaluation pipelines for the following datasets:

- HDFS Log Dataset.
- BGL Log Dataset.
- RCAEval Dataset.
- Alibaba Batch Task Dataset.

### HDFS

```bash
python -m autopipelineops benchmark hdfs --data /path/to/HDFS.log --labels /path/to/anomaly_label.csv --out results/hdfs
```

### BGL

```bash
python -m autopipelineops benchmark bgl --data /path/to/BGL.log --out results/bgl
```

### RCAEval

Download the required dataset:

```bash
python -m autopipelineops download rcaeval --suite RE2 --system OB --out data/rcaeval
```

Run evaluation:

```bash
python -m autopipelineops benchmark rcaeval --data data/rcaeval --suite RE2 --horizon 300 --out results/rcaeval
```

### Alibaba

```bash
python -m autopipelineops benchmark alibaba --data /path/to/batch_task.csv --horizon 300 --out results/alibaba
```

**Note:** Benchmark datasets must be obtained separately. Refer to `docs/BENCHMARKS.md` for dataset formats and usage instructions.

## Real-Time HTTP Runtime Demonstration

The project includes an isolated HTTP runtime environment consisting of three services:

1. Source Service.
2. Transformation Service.
3. Sink Service.

The runtime demonstration supports:
- HTTP-based data processing.
- Fault injection.
- Service performance monitoring.
- Failure identification.
- Recovery action execution.
- Output record validation.
- SLA verification.
- Telemetry and event logging.

### Run the Local Demonstration

For an application error:

```bash
python testbed/run_lab.py --local --fault error --out results/http_lab
```

For a delay-related fault:

```bash
python testbed/run_lab.py --local --fault delay --out results/http_delay
```

### Docker Execution

Set a unique control token before starting the services.

```bash
docker compose -f testbed/docker-compose.yml up --build -d
```

Run the demonstration:

```bash
python testbed/run_lab.py --out results/docker_lab
```

Stop the services:

```bash
docker compose -f testbed/docker-compose.yml down
```

The HTTP runtime lab uses a rule-based recovery controller and is isolated from the learned recovery model. It is intended for controlled local testing, not direct production deployment.

## Results and Performance Evaluation

The framework produces structured outputs for analyzing pipeline performance.

### Generated Outputs

- Model checkpoints.
- Training history.
- Policy training history.
- Evaluation metrics.
- Root cause diagnosis results.
- Recovery action records.
- Incident-level CSV files.
- Performance comparison reports.
- Scalability measurements.
- Statistical analysis.
- Visualization figures.

### Performance Metrics

The evaluation includes:

- Anomaly detection performance.
- Failure prediction performance.
- Root cause identification performance.
- Recovery success rate.
- Mean Time to Recovery (MTTR).
- SLA violation measurements.
- Recovery cost.
- Scalability and inference performance.

### Visualization Outputs

The framework supports the export of figures in:

- PNG.
- PDF.
- SVG.

Existing verified example outputs are available in the `examples/` directory.

## Reproducibility and Configuration

The project provides configurable execution settings through YAML files.

- `configs/quick.yaml` – Lightweight execution configuration.
- `configs/full.yaml` – Extended execution configuration.

The configuration files control experiment settings, model parameters, workload characteristics, service topology, recovery settings, and evaluation options.

Execution outputs are saved in the specified results directory. Checkpoints and configuration files can be used to reproduce and inspect individual runs.

The framework includes a configurable simulation environment for evaluating pipeline behavior, alongside separate public benchmark evaluation and local HTTP runtime testing. Simulation results and actual runtime measurements should be interpreted according to their respective execution environments.

## Documentation

Additional technical documentation is available in the `docs/` directory:

- `METHODOLOGY.md` – Detailed methodology and algorithm mapping.
- `BENCHMARKS.md` – Public benchmark datasets and evaluation procedures.
- `VERIFICATION.md` – Implementation verification and execution information.

## Safety and Usage

- Keep runtime control endpoints restricted to trusted local environments.
- Do not expose the HTTP control interface to public networks.
- Use appropriate resource limits when executing full configurations.
- Follow the original licensing and usage conditions of external datasets and software dependencies.
- Verify the deployment environment before using recovery operations on operational systems.

## Future Enhancements

Potential extensions include:

- Integration with Apache Airflow and Apache Kafka.
- Support for Spark and Flink pipeline environments.
- Advanced graph-based dependency analysis.
- Improved failure propagation modeling.
- Distributed pipeline monitoring.
- Enhanced recovery policy optimization.
- Integration with cloud-native monitoring platforms.
- Production-oriented deployment and security mechanisms.

## License

Please establish and add the appropriate license before distributing this repository publicly. Ensure that all external datasets, dependencies, and third-party components are used according to their respective licenses.

## Acknowledgement

This project brings together multimodal deep learning, graph-based root cause analysis, reinforcement learning, and SLA-aware recovery techniques to support intelligent and reliable hybrid data pipeline operations.

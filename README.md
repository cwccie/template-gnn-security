# template-gnn-security

Reference architecture template for using Graph Neural Networks (GNNs) for
network security anomaly detection. This library provides graph construction
from network flow data, GNN-based inference for anomaly detection, temporal
graph support, and Grafana visualization export.

## Architecture

```
                    +------------------+
                    |  Network Flows   |
                    |  (NetFlow/PCAP)  |
                    +--------+---------+
                             |
                    +--------v---------+
                    |  Graph Builder   |
                    |  - Nodes: IPs    |
                    |  - Edges: Flows  |
                    |  - Features      |
                    +--------+---------+
                             |
              +--------------+--------------+
              |              |              |
     +--------v---+  +------v------+  +----v--------+
     |  Temporal   |  |   Feature   |  |   Static    |
     |  Snapshots  |  | Engineering |  |   Graph     |
     +--------+---+  +------+------+  +----+--------+
              |              |              |
              +--------------+--------------+
                             |
                    +--------v---------+
                    |   GNN Models     |
                    |  - GCN           |
                    |  - GAT           |
                    |  - Autoencoder   |
                    +--------+---------+
                             |
              +--------------+--------------+
              |              |              |
     +--------v---+  +------v------+  +----v--------+
     |  Anomaly   |  |  Traffic    |  |    Risk     |
     |  Detection |  | Classifier  |  |   Scorer    |
     +--------+---+  +------+------+  +----+--------+
              |              |              |
              +--------------+--------------+
                             |
              +--------------+--------------+
              |                             |
     +--------v---------+       +----------v--------+
     |  Grafana Export   |       |  Security Reports |
     |  - Dashboards     |       |  - JSON / MD      |
     |  - Alert Panels   |       |  - Recommendations|
     +-------------------+       +-------------------+
```

## Features

- **Graph Construction**: Build network graphs from flow data with
  configurable node and edge features
- **Temporal Graphs**: Sliding-window snapshots for time-series analysis
- **Feature Engineering**: Degree centrality, PageRank, clustering
  coefficient, protocol entropy, fan-in/fan-out ratios
- **GNN Models**: Graph Convolutional Network (GCN) and Graph Attention
  Network (GAT) implementations in pure NumPy (no PyTorch Geometric
  dependency)
- **Graph Autoencoder**: Reconstruction-error based anomaly detection
- **Detection Pipeline**: End-to-end anomaly detection with node-level
  and edge-level scoring
- **Traffic Classification**: Normal, scan, DDoS, exfiltration,
  lateral movement
- **Risk Scoring**: Combines model confidence, graph centrality, and
  historical baselines
- **Grafana Export**: Dashboard JSON generation with anomaly timelines,
  network graphs, and risk heatmaps
- **Security Reports**: JSON and Markdown report generation with
  recommended actions

## Installation

```bash
pip install template-gnn-security
```

For development:

```bash
git clone https://github.com/cwccie/template-gnn-security.git
cd template-gnn-security
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quick Start

```python
from template_gnn_security.graph.builder import GraphBuilder
from template_gnn_security.models.gcn import GCNModel
from template_gnn_security.detection.anomaly import AnomalyDetector

# Build graph from network flows
builder = GraphBuilder()
flows = [
    {"src": "10.0.0.1", "dst": "10.0.0.2", "bytes": 1500, "packets": 10, "duration": 1.2, "protocol": "TCP"},
    {"src": "10.0.0.2", "dst": "10.0.0.3", "bytes": 800, "packets": 5, "duration": 0.5, "protocol": "UDP"},
]
graph = builder.build(flows)

# Run GCN inference
model = GCNModel(input_dim=graph.node_features.shape[1], hidden_dim=16, output_dim=2, num_layers=2)
output = model.forward(graph.adjacency_matrix, graph.node_features)

# Detect anomalies
detector = AnomalyDetector(threshold=0.8)
alerts = detector.detect(graph)
```

## CLI

```bash
# Build graph from flow data
tgnn build-graph --input flows.json --output graph.json

# Train a model
tgnn train --data training_data.json --model gcn --epochs 100

# Run anomaly detection
tgnn detect --input flows.json --threshold 0.8

# Evaluate model performance
tgnn evaluate --predictions pred.json --labels labels.json

# Export Grafana dashboard
tgnn export --format grafana --output dashboard.json
```

## Docker

```bash
docker-compose up -d
```

Services:
- **detector**: GNN anomaly detection service
- **grafana**: Visualization dashboard (port 3000)
- **prometheus**: Metrics collection (port 9090)

## Project Structure

```
src/template_gnn_security/
    graph/
        builder.py      -- Graph construction from network data
        temporal.py     -- Temporal graph snapshots
        features.py     -- Node/edge feature engineering
    models/
        gcn.py          -- Graph Convolutional Network
        gat.py          -- Graph Attention Network
        autoencoder.py  -- Graph autoencoder for anomaly detection
    detection/
        anomaly.py      -- Anomaly detection pipeline
        classifier.py   -- Traffic classification
        scorer.py       -- Risk scoring
    training/
        dataset.py      -- Dataset preparation
        trainer.py      -- Training loop template
        evaluation.py   -- Model evaluation metrics
    export/
        grafana.py      -- Grafana dashboard JSON generator
        reports.py      -- Security report generator
    cli.py              -- Click CLI interface
```

## Testing

```bash
pytest -v
```

## License

MIT License. Copyright (c) 2026 Corey Wade.

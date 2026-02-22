"""Click CLI interface for template-gnn-security."""

from __future__ import annotations

import json
import logging
import sys

import click

logger = logging.getLogger("template_gnn_security")


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable debug logging.")
def cli(verbose: bool) -> None:
    """Template GNN Security -- network anomaly detection with graph neural networks."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )


@cli.command("build-graph")
@click.option("--input", "-i", "input_path", required=True, type=click.Path(exists=True),
              help="Path to JSON file containing flow records.")
@click.option("--output", "-o", "output_path", required=True, type=click.Path(),
              help="Output path for graph JSON.")
@click.option("--directed/--undirected", default=True, help="Build directed graph.")
@click.option("--self-loops/--no-self-loops", default=True, help="Add self-loops.")
def build_graph(input_path: str, output_path: str, directed: bool, self_loops: bool) -> None:
    """Construct a network graph from flow data."""
    from template_gnn_security.graph.builder import GraphBuilder

    with open(input_path) as fh:
        flows = json.load(fh)

    builder = GraphBuilder(directed=directed, self_loops=self_loops)
    graph = builder.build(flows)

    result = {
        "num_nodes": graph.num_nodes,
        "num_edges": graph.num_edges,
        "node_ids": graph.node_ids,
        "adjacency_matrix": graph.adjacency_matrix.tolist(),
        "node_features": graph.node_features.tolist(),
        "metadata": graph.metadata,
    }

    with open(output_path, "w") as fh:
        json.dump(result, fh, indent=2)
    click.echo(f"Graph built: {graph.num_nodes} nodes, {graph.num_edges} edges -> {output_path}")


@cli.command("train")
@click.option("--data", "-d", "data_path", required=True, type=click.Path(exists=True),
              help="Path to training data JSON.")
@click.option("--model", "-m", "model_type", default="gcn",
              type=click.Choice(["gcn", "gat", "autoencoder"]),
              help="Model type to train.")
@click.option("--epochs", default=100, type=int, help="Number of training epochs.")
@click.option("--hidden-dim", default=16, type=int, help="Hidden layer dimension.")
@click.option("--output", "-o", "output_path", default=None, type=click.Path(),
              help="Output path for training results JSON.")
def train(
    data_path: str,
    model_type: str,
    epochs: int,
    hidden_dim: int,
    output_path: str | None,
) -> None:
    """Train a GNN model on labelled graph data."""
    import numpy as np

    from template_gnn_security.graph.builder import GraphBuilder
    from template_gnn_security.models.autoencoder import GraphAutoencoder
    from template_gnn_security.models.gat import GATModel
    from template_gnn_security.models.gcn import GCNModel
    from template_gnn_security.training.trainer import (
        TrainingConfig,
        train_autoencoder,
        train_node_classification,
    )

    with open(data_path) as fh:
        data = json.load(fh)

    builder = GraphBuilder()
    graph = builder.build(data.get("flows", []))
    labels = np.array(data.get("labels", [0] * graph.num_nodes), dtype=np.int64)
    num_classes = int(labels.max()) + 1 if len(labels) > 0 else 2

    config = TrainingConfig(epochs=epochs)
    n = graph.num_nodes
    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    if n > 0:
        split = max(1, int(n * 0.7))
        train_mask[:split] = True
        val_mask[split:] = True

    if model_type == "autoencoder":
        model = GraphAutoencoder(
            input_dim=graph.node_features.shape[1],
            hidden_dim=hidden_dim,
        )
        result = train_autoencoder(model, graph.adjacency_matrix, graph.node_features, config)
    else:
        if model_type == "gat":
            model = GATModel(
                input_dim=graph.node_features.shape[1],
                hidden_dim=hidden_dim,
                output_dim=num_classes,
            )
        else:
            model = GCNModel(
                input_dim=graph.node_features.shape[1],
                hidden_dim=hidden_dim,
                output_dim=num_classes,
            )
        result = train_node_classification(
            model, graph.adjacency_matrix, graph.node_features,
            labels, train_mask, val_mask, config,
        )

    summary = {
        "model_type": model_type,
        "epochs_run": len(result.train_losses),
        "best_epoch": result.best_epoch,
        "best_val_loss": result.best_val_loss,
        "final_train_loss": result.train_losses[-1] if result.train_losses else None,
    }

    if output_path:
        with open(output_path, "w") as fh:
            json.dump(summary, fh, indent=2)

    click.echo(f"Training complete: {model_type}, {len(result.train_losses)} epochs")
    click.echo(f"Best epoch: {result.best_epoch}, best loss: {result.best_val_loss:.4f}")


@cli.command("detect")
@click.option("--input", "-i", "input_path", required=True, type=click.Path(exists=True),
              help="Path to JSON file with flow records.")
@click.option("--threshold", "-t", default=0.5, type=float,
              help="Anomaly score threshold.")
@click.option("--output", "-o", "output_path", default=None, type=click.Path(),
              help="Output path for alerts JSON.")
def detect(input_path: str, threshold: float, output_path: str | None) -> None:
    """Run anomaly detection on network flow data."""
    from template_gnn_security.detection.anomaly import AnomalyDetector

    with open(input_path) as fh:
        flows = json.load(fh)

    detector = AnomalyDetector(threshold=threshold)
    alerts = detector.detect_from_flows(flows)

    results = [
        {
            "type": a.alert_type,
            "entity": a.entity,
            "score": round(a.score, 4),
            "threshold": a.threshold,
        }
        for a in alerts
    ]

    if output_path:
        with open(output_path, "w") as fh:
            json.dump(results, fh, indent=2)

    click.echo(f"Detection complete: {len(alerts)} alerts (threshold={threshold})")
    for a in alerts[:10]:
        click.echo(f"  [{a.alert_type}] {a.entity}: score={a.score:.4f}")
    if len(alerts) > 10:
        click.echo(f"  ... and {len(alerts) - 10} more")


@cli.command("evaluate")
@click.option("--predictions", "-p", required=True, type=click.Path(exists=True),
              help="Path to predictions JSON (list of integers).")
@click.option("--labels", "-l", required=True, type=click.Path(exists=True),
              help="Path to ground-truth labels JSON (list of integers).")
@click.option("--output", "-o", "output_path", default=None, type=click.Path(),
              help="Output path for evaluation results JSON.")
def evaluate(predictions: str, labels: str, output_path: str | None) -> None:
    """Evaluate model predictions against ground truth."""
    import numpy as np

    from template_gnn_security.training.evaluation import evaluate_classification

    with open(predictions) as fh:
        y_pred = np.array(json.load(fh), dtype=np.int64)
    with open(labels) as fh:
        y_true = np.array(json.load(fh), dtype=np.int64)

    result = evaluate_classification(y_true, y_pred)

    summary = {
        "accuracy": round(result.accuracy, 4),
        "macro_precision": round(result.macro_precision, 4),
        "macro_recall": round(result.macro_recall, 4),
        "macro_f1": round(result.macro_f1, 4),
        "precision_per_class": {str(k): round(v, 4) for k, v in result.precision_per_class.items()},
        "recall_per_class": {str(k): round(v, 4) for k, v in result.recall_per_class.items()},
        "f1_per_class": {str(k): round(v, 4) for k, v in result.f1_per_class.items()},
    }

    if output_path:
        with open(output_path, "w") as fh:
            json.dump(summary, fh, indent=2)

    click.echo(f"Accuracy: {result.accuracy:.4f}")
    click.echo(f"Macro F1: {result.macro_f1:.4f}")
    click.echo(f"Macro Precision: {result.macro_precision:.4f}")
    click.echo(f"Macro Recall: {result.macro_recall:.4f}")


@cli.command("export")
@click.option("--format", "-f", "fmt", default="grafana",
              type=click.Choice(["grafana", "json", "markdown"]),
              help="Export format.")
@click.option("--input", "-i", "input_path", default=None, type=click.Path(exists=True),
              help="Input alerts JSON (optional).")
@click.option("--output", "-o", "output_path", required=True, type=click.Path(),
              help="Output file path.")
@click.option("--title", default="GNN Security Dashboard", help="Dashboard title.")
def export(fmt: str, input_path: str | None, output_path: str, title: str) -> None:
    """Export detection results to Grafana dashboards or reports."""
    from template_gnn_security.detection.anomaly import AnomalyAlert
    from template_gnn_security.export.grafana import export_dashboard_json, generate_dashboard
    from template_gnn_security.export.reports import export_json, export_markdown, generate_report

    alerts: list[AnomalyAlert] = []
    if input_path:
        with open(input_path) as fh:
            raw = json.load(fh)
        for entry in raw:
            alerts.append(AnomalyAlert(
                alert_type=entry.get("type", "node"),
                entity=entry.get("entity", "unknown"),
                score=entry.get("score", 0.0),
                threshold=entry.get("threshold", 0.5),
            ))

    if fmt == "grafana":
        dashboard = generate_dashboard(title=title, alerts=alerts)
        export_dashboard_json(dashboard, output_path)
        click.echo(f"Grafana dashboard exported to {output_path}")
    elif fmt == "json":
        report = generate_report(alerts)
        export_json(report, output_path)
        click.echo(f"JSON report exported to {output_path}")
    elif fmt == "markdown":
        report = generate_report(alerts)
        export_markdown(report, output_path)
        click.echo(f"Markdown report exported to {output_path}")

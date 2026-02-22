"""Dataset preparation for GNN training.

Provides utilities for creating labelled graph datasets and splitting them
into train / validation / test sets while preserving temporal order.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from template_gnn_security.graph.builder import GraphBuilder, NetworkGraph

logger = logging.getLogger(__name__)


@dataclass
class GraphDataset:
    """A collection of labelled graphs for training / evaluation."""

    graphs: List[NetworkGraph]
    labels: np.ndarray  # (num_graphs,) or per-node labels list
    split: str = "full"  # "train", "val", "test", or "full"

    @property
    def num_samples(self) -> int:
        return len(self.graphs)


@dataclass
class NodeDataset:
    """Single-graph dataset with per-node labels."""

    graph: NetworkGraph
    node_labels: np.ndarray  # (N,) integer class labels
    train_mask: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    val_mask: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))
    test_mask: np.ndarray = field(default_factory=lambda: np.array([], dtype=bool))


def create_graph_dataset(
    flow_sequences: Sequence[Sequence[Dict[str, Any]]],
    labels: Sequence[int],
    builder: Optional[GraphBuilder] = None,
) -> GraphDataset:
    """Build a graph dataset from multiple flow sequences.

    Parameters
    ----------
    flow_sequences : sequence of sequence of dict
        Each inner sequence is a set of flows forming one graph.
    labels : sequence of int
        One label per flow sequence (graph-level labels).
    builder : GraphBuilder | None
        Graph builder; created with defaults if omitted.
    """
    builder = builder or GraphBuilder()
    graphs = [builder.build(flows) for flows in flow_sequences]
    return GraphDataset(
        graphs=graphs,
        labels=np.array(labels, dtype=np.int64),
    )


def temporal_train_test_split(
    dataset: GraphDataset,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
) -> Tuple[GraphDataset, GraphDataset, GraphDataset]:
    """Split a graph dataset preserving temporal order.

    The first ``train_ratio`` fraction of samples go to training, the next
    ``val_ratio`` to validation, and the remainder to test.
    """
    n = dataset.num_samples
    train_end = max(1, int(n * train_ratio))
    val_end = max(train_end + 1, int(n * (train_ratio + val_ratio)))

    train = GraphDataset(
        graphs=dataset.graphs[:train_end],
        labels=dataset.labels[:train_end],
        split="train",
    )
    val = GraphDataset(
        graphs=dataset.graphs[train_end:val_end],
        labels=dataset.labels[train_end:val_end],
        split="val",
    )
    test = GraphDataset(
        graphs=dataset.graphs[val_end:],
        labels=dataset.labels[val_end:],
        split="test",
    )
    logger.info(
        "Split dataset: train=%d, val=%d, test=%d",
        train.num_samples, val.num_samples, test.num_samples,
    )
    return train, val, test


def create_node_dataset(
    graph: NetworkGraph,
    node_labels: np.ndarray,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> NodeDataset:
    """Create a node-level dataset with random train/val/test masks."""
    n = graph.num_nodes
    rng = np.random.default_rng(seed)
    indices = rng.permutation(n)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)
    train_mask[indices[:train_end]] = True
    val_mask[indices[train_end:val_end]] = True
    test_mask[indices[val_end:]] = True

    return NodeDataset(
        graph=graph,
        node_labels=node_labels,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )

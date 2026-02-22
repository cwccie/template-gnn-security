"""Temporal graph builder -- sliding-window snapshots over flow data.

Produces a sequence of :class:`NetworkGraph` objects, each representing network
activity within a fixed time window.  Useful for temporal GNN analysis where
graph evolution matters (e.g., detecting slow scans or lateral movement).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Sequence

from template_gnn_security.graph.builder import GraphBuilder, NetworkGraph

logger = logging.getLogger(__name__)


class TemporalGraphBuilder:
    """Build a sequence of time-windowed graph snapshots.

    Parameters
    ----------
    window_seconds : float
        Duration of each time window in seconds.
    stride_seconds : float | None
        Stride between consecutive windows.  Defaults to ``window_seconds``
        (no overlap).  Set smaller than ``window_seconds`` for overlapping
        windows.
    builder : GraphBuilder | None
        Underlying graph builder.  A default one is created if not provided.
    """

    def __init__(
        self,
        window_seconds: float = 60.0,
        stride_seconds: float | None = None,
        builder: GraphBuilder | None = None,
    ) -> None:
        self.window_seconds = window_seconds
        self.stride_seconds = stride_seconds if stride_seconds is not None else window_seconds
        self.builder = builder or GraphBuilder()

    def build_sequence(
        self,
        flows: Sequence[Dict[str, Any]],
        time_key: str = "timestamp",
    ) -> List[NetworkGraph]:
        """Partition *flows* into time windows and build one graph per window.

        Parameters
        ----------
        flows : sequence of dict
            Each dict must contain a *time_key* field (numeric epoch seconds)
            plus the fields expected by :class:`GraphBuilder`.
        time_key : str
            Key used to extract the timestamp from each flow record.

        Returns
        -------
        list[NetworkGraph]
            Ordered sequence of graph snapshots.
        """
        if not flows:
            return []

        sorted_flows = sorted(flows, key=lambda f: f[time_key])
        t_min = sorted_flows[0][time_key]
        t_max = sorted_flows[-1][time_key]

        snapshots: List[NetworkGraph] = []
        window_start = t_min

        while window_start <= t_max:
            window_end = window_start + self.window_seconds
            window_flows = [
                f for f in sorted_flows
                if window_start <= f[time_key] < window_end
            ]

            if window_flows:
                graph = self.builder.build(window_flows)
                graph.metadata["window_start"] = window_start
                graph.metadata["window_end"] = window_end
                snapshots.append(graph)

            window_start += self.stride_seconds

        logger.info(
            "Built %d temporal snapshots (window=%.1fs, stride=%.1fs)",
            len(snapshots),
            self.window_seconds,
            self.stride_seconds,
        )
        return snapshots

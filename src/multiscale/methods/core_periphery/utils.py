# Local weighted adaptation of cpnet interfaces; see notices/core-periphery-detection.txt.
"""Convert NetworkX networks or sparse matrices for weighted Lip detection."""

import networkx as nx
import numpy as np
from scipy import sparse


def to_adjacency_matrix(net, weight=None):
    """Return a float CSR matrix and its matching node order."""
    if isinstance(net, nx.Graph):
        return sparse.csr_matrix(nx.adjacency_matrix(net, weight=weight), dtype=np.float64), net.nodes()
    if sparse.issparse(net) or isinstance(net, np.ndarray):
        return sparse.csr_matrix(net, dtype=np.float64), np.arange(net.shape[0])
    raise TypeError(f"Unsupported network type: {type(net).__name__}")

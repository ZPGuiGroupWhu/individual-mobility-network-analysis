# Local weighted adaptation of cpnet interfaces; see notices/core-periphery-detection.txt.
"""Base interface for core-periphery detection and scoring."""

from abc import ABCMeta, abstractmethod

import numpy as np

from . import utils


class CPAlgorithm(metaclass=ABCMeta):
    def __init__(self):
        self.x_ = []
        self.c_ = []
        self.Q_ = []
        self.qs_ = []

    @abstractmethod
    def detect(self):
        """Private."""
        pass

    @abstractmethod
    def _score(self, A, c, x):
        """Private."""
        pass

    def pairing(self, labels, a):
        return dict(zip(labels, a))

    def depairing(self, labels, d):
        return np.array([d[x] for x in labels])

    def get_pair_id(self):
        return self.pairing(self.nodelabel, self.c_)

    def get_coreness(self):
        """Get the coreness of each node."""
        return self.pairing(self.nodelabel, self.x_)

    def score(self, G, c, x, weight=None):
        """Get score of core-periphery pairs."""
        A, nodelabel = utils.to_adjacency_matrix(G, weight=weight)
        c = self.depairing(nodelabel, c)
        x = self.depairing(nodelabel, x)
        return self._score(A, c, x)

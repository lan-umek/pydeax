"""
Machine-learning augmentation of DEA.

* :func:`dea_tree` -- regression tree (or random forest) that explains
  efficiency using contextual variables; gives feature importances and
  reading-friendly decision rules.
* :func:`peer_embedding` -- 2-D PCA of the lambda matrix; DMUs that share
  peers cluster together.  Useful for spotting sub-populations.
* :func:`efficiency_clustering` -- KMeans on the slack pattern; groups
  DMUs by HOW they are inefficient, not just by efficiency value.
"""
from .dea_tree import dea_tree
from .embedding import peer_embedding
from .clustering import efficiency_clustering

__all__ = ["dea_tree", "peer_embedding", "efficiency_clustering"]

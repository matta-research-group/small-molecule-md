"""Aggregation / structure analysis shared by the live (in-runner) and offline (trajectory) paths.

groups.py  : per-molecule atom groups derived automatically from the build output (rings by chemical type,
             side chains by type, RDF atom selections, end-to-end atoms). Molecule-agnostic.
frame.py   : per-frame quantities (all distances with MDAnalysis.lib.distances, backend="distopia"):
             ring centres/normals, pi-stacking (our criteria + armadillo's), aggregates, order parameters,
             RDF histograms, side-chain end-to-end distances. Stashes the frame's face-to-face molecule
             contacts (last_contacts) for the network analysis.
network.py : networkx aggregate-network analysis built on frame.py's face-to-face contacts (largest
             aggregate, node analysis, 3D percolation via periodic image tracking, cross-frame similarity of
             the largest aggregate, kugupu-style contact ON/OFF lifetimes). Pure numpy + networkx; optional.
run.py     : offline job over the production trajectory -> files + W&B summary (incl. the network metrics).
"""

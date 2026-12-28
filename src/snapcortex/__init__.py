"""Small brain. Snap-in knowledge.

Snapcortex is a research package about knowledge that lives outside a model: topics are compressed
into small packs, plugged into a brain whose weights never change, recalled through an associative
network and, where notes disagree, filtered by a gatekeeper.

The parts are imported from their modules, for example ``from snapcortex.network import
AssociativeNetwork``. Everything except the brain, the codecs, the coder and the gate runs on NumPy
alone.
"""

__version__ = "0.1.0"

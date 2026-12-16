"""flybrain: a Drosophila connectome spiking brain driving a hexapod.

Layers, bottom up:

* :mod:`flybrain.connectome` -- FlyWire tables -> packed CSR graph
* :mod:`flybrain.engine`     -- leaky integrate-and-fire simulation
* :mod:`flybrain.vision`     -- camera -> percepts (threat, food)
* :mod:`flybrain.control`    -- percepts -> neural drive, spikes -> motor command
* :mod:`flybrain.robot`      -- motor command -> gait -> servo link
* :mod:`flybrain.viz`        -- live view of the brain
* :mod:`flybrain.runtime`    -- the loop that ties them together
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]

"""A run's checkpoint: the running simulation at a decision, to continue from.

``checkpoint: {at: t}`` saves the run at its first decision at or after ``t``
(simulated seconds), before that decision is applied, to ``checkpoint.pkl`` in
the run's output directory; ``checkpoint.stop`` ends the run there. A run with
``start_from: <checkpoint.pkl>`` continues it: both engines, the source, the
recorders, the event queue and the pending decision are as they were, and the
outputs cover the whole run from its start. The continuing run takes nothing
else from its own configuration except its output directory, ``until`` and the
events its source adds through ``Source.resumed`` (``casim.sources.base``), for
example another draw of the future process times. A checkpoint is read by the
same code and scenario that wrote it.
"""

from __future__ import annotations

import pickle
from pathlib import Path

from casim.events.base_events import Event
from casim.sources.base import LOCAL, source_class

FILE = "checkpoint.pkl"


def save(path: Path, prepared, snapshot) -> None:
    """Pickle ``prepared`` (casim.run.Prepared) with its pending ``snapshot``."""
    sim = prepared.sim
    progress, sim._pbar = sim._pbar, None
    try:
        payload = pickle.dumps({"prepared": prepared, "snapshot": snapshot,
                                "event_counter": Event.event_counter},
                               protocol=pickle.HIGHEST_PROTOCOL)
    finally:
        sim._pbar = progress
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def load(path: Path, scenario_dir: Path):
    """The ``Prepared`` and pending snapshot saved at ``path``."""
    if (Path(scenario_dir) / "source.py").exists():
        source_class(LOCAL, Path(scenario_dir))   # registers the scenario's source module
    payload = pickle.loads(Path(path).read_bytes())
    # New events keep sorting after the restored ones at the same time and priority.
    Event.event_counter = max(Event.event_counter, payload["event_counter"])
    return payload["prepared"], payload["snapshot"]

"""Run a scenario directory: validate, simulate, decide, write the outputs."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path
from time import perf_counter

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf, open_dict
from casim.planning import Accepts, TourStates

from casim import checkpoint
from casim.config.data_card import load_and_flatten_data_card
from casim.config.setup import DecisionSetup, resolve
from casim.decision_engine.decision_engine import DecisionEngine, DecisionResult
from casim.domain_objects.sim_domain import SimWarehouseDomain
from casim.events.operational_events import NodeArrival, TravelEvent
from casim.outputs.audit import BaselineCapture
from casim.outputs.facts import FactsRecorder
from casim.outputs.kpis import KPILogger
from casim.outputs.reference import compare_with_reference
from casim.outputs.trace import TraceRecorder
from casim.outputs.write import write_outputs
from casim.simulation_engine.simulation_engine import SimulationEngine
from casim.sources.base import Source, SourceLoader, build_source, release

SCENARIO_FILE = "scenario.yaml"
REFERENCE_FILE = "reference.csv"


# Run settings a scenario need not declare (casim.checkpoint).
RUN_SETTINGS = ("checkpoint", "start_from", "until")


def compose_scenario(scenario_dir: Path, overrides: list[str] = (),
                     output_dir: Path | None = None) -> DictConfig:
    """Compose ``scenario.yaml`` with the run settings every scenario shares.

    ``choices`` records the file chosen in every group (for example
    ``choices.decisions``), so that ``reference.csv`` can select rows by them.
    """
    scenario_dir = scenario_dir.resolve()
    # The run settings below are not in scenario.yaml: set them like its keys.
    overrides = [f"++{item}" if item.split("=", 1)[0].split(".")[0] in RUN_SETTINGS
                 and not item.startswith("+") else item for item in overrides]
    with initialize_config_dir(config_dir=str(scenario_dir), version_base="1.3"):
        cfg = compose(config_name=SCENARIO_FILE.removesuffix(".yaml"),
                      overrides=list(overrides), return_hydra_config=True)
    choices = {group: choice for group, choice in cfg.hydra.runtime.choices.items()
               if not group.startswith("hydra") and choice is not None}
    with open_dict(cfg):
        del cfg["hydra"]
    output_dir = (output_dir or scenario_dir / "outputs" / "run").resolve()
    shared = OmegaConf.create({
        "choices": choices,
        "scenario_dir": scenario_dir.as_posix(),
        "project_root": Path.cwd().resolve().as_posix(),
        "instances_base": (scenario_dir / "data").as_posix(),
        "cache_base": (output_dir / "cache").as_posix(),
        "luigi": {"log_level": "CRITICAL", "logdir": None, "background": None,
                  "logging_conf_file": None},
        "experiment": {"output_dir": output_dir.as_posix(),
                       "instance_name": cfg.get("name", scenario_dir.name),
                       "audit": False},
        # Travel granularity (casim.events.operational_events.TravelEvent).
        "travel": "edge",
        # casim.checkpoint: save the run at its first decision at or after
        # checkpoint.at (simulated seconds); start_from continues a saved run;
        # until ends a run at its first decision after that time.
        "checkpoint": {"at": None, "stop": False},
        "start_from": None,
        "until": None,
    })
    return OmegaConf.merge(shared, cfg)


def _override_value(value) -> str:
    """A value as Hydra override syntax."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        return "[" + ",".join(_override_value(item) for item in value) + "]"
    text = str(value)
    return f"'{text}'" if any(c in text for c in ",[]{}()'\"=") else text


def sweep_overrides(cfg: DictConfig) -> list[tuple[str, list[str]]]:
    """The runs of a ``sweep`` group file: the product of its axes, each with a name.

    A sweep file maps override keys to a value (set in every run) or a list
    of values (an axis), for example ``source.filepath: [a.txt, b.txt]`` and
    ``decisions: [x, y]``. A mapping is an axis of named cases, each a mapping
    of overrides set together (``{}`` sets none), for example
    ``staffing: {L: {}, P: {source.roster.pickers: [25, 17]}}``. A run's name,
    its output folder, joins ``axis=value`` (the key's last part) or
    ``axis=case`` for the axes with more than one entry.
    """
    if not cfg.get("sweep"):
        return []
    sweep = OmegaConf.to_container(cfg.sweep, resolve=True)
    short = [key.rsplit(".", 1)[-1] for key in sweep]
    axes = []
    for (key, values), label in zip(sweep.items(), short):
        label = key if short.count(label) > 1 else label
        if isinstance(values, dict):
            cases = [(name, [f"{k}={_override_value(v)}" for k, v in (case or {}).items()])
                     for name, case in values.items()]
        else:
            values = values if isinstance(values, list) else [values]
            cases = [(_override_value(v), [f"{key}={_override_value(v)}"]) for v in values]
        axes.append([(f"{label}={name}" if len(cases) > 1 else "", items)
                     for name, items in cases])
    runs = []
    for combination in product(*axes):
        name = ",".join(part for part, _ in combination if part) or "run"
        name = "".join("_" if c in '<>:"/\\|?* ' else c for c in name)
        runs.append((name, [item for _, items in combination for item in items]))
    return runs


def check(cfg: DictConfig) -> dict[str, DecisionSetup]:
    """Validate the configuration as ``run`` uses it; raise on the first error."""
    if "source" not in cfg or "name" not in cfg.source:
        raise ValueError("scenario.yaml needs source: {name: ..., ...}")
    if "exogenous" in cfg:
        raise ValueError("exogenous: is not a configuration key; a scenario's source yields "
                         "its exogenous events")
    setups = resolve(cfg, load_and_flatten_data_card(cfg.data_card))
    check_travel(cfg.get("travel", "edge"), setups)
    return setups


def check_travel(travel: str, setups: dict[str, DecisionSetup]) -> None:
    """``travel: pick`` walks to the next pick node in one event.

    It gives the same times and distances as edge travel only if nothing
    happens at the nodes in between: no decision is triggered by a travel or
    node arrival, and no decision may revise a started tour (whose route would
    be replaced inside a leg).
    """
    if travel not in ("edge", "pick"):
        raise ValueError(f"travel must be edge or pick, not {travel!r}")
    if travel == "edge":
        return
    for name, setup in setups.items():
        edge_triggers = [trigger.__name__ for trigger in setup.trigger_types
                         if trigger in (TravelEvent, NodeArrival)]
        if edge_triggers:
            raise ValueError(f"{name}: travel: pick has no event per edge for the "
                             f"triggers {edge_triggers}")
        info, scope = setup.config.state_information, setup.config.scope
        if (TourStates.STARTED in info.tours
                and scope.accepts(TourStates.STARTED) is not Accepts.NONE):
            raise ValueError(f"{name}: travel: pick cannot replace a started tour's "
                             "route inside a leg; use travel: edge")


@dataclass(frozen=True)
class RunResult:
    """Where a run wrote its outputs, and its trace digest."""

    output_dir: Path
    trace_digest: str
    event_count: int


def _engines(cfg: DictConfig, setups: dict[str, DecisionSetup], source,
             recorder: TraceRecorder, facts: FactsRecorder,
             ) -> tuple[SimulationEngine, DecisionEngine]:
    output_dir = Path(cfg.experiment.output_dir)
    loggers = [KPILogger(), recorder, facts]
    if cfg.experiment.audit:
        loggers.append(BaselineCapture(output_dir / "audit.json"))
    triggers = {trigger: tuple(name for name, setup in setups.items()
                               if trigger in setup.trigger_types)
                for setup in setups.values() for trigger in setup.trigger_types}
    simulation = SimulationEngine(
        state_adapters={name: setup.adapter for name, setup in setups.items()},
        problem_classes={name: setup.problem_class for name, setup in setups.items()},
        data_loader=SourceLoader(source),
        domain_cache_path=str(Path(cfg.cache_base) / "dynamic_info.pkl"),
        loader_kwargs={},
        triggers_map=triggers,
        conditions_map={name: setup.conditions for name, setup in setups.items()},
        precedence={name: setup.config.precedence for name, setup in setups.items()},
        periods={name: setup.period_s for name, setup in setups.items()
                 if setup.period_s is not None},
        event_loggers=loggers,
        travel=cfg.get("travel", "edge"),
    )
    decision = DecisionEngine(
        solver_map={name: setup.solver for name, setup in setups.items()
                    if setup.solver is not None},
        solution_rankers={name: setup.ranker for name, setup in setups.items()
                          if setup.ranker is not None},
        commitment_policies={name: setup.commitment_policy
                             for name, setup in setups.items()
                             if setup.commitment_policy is not None},
        start_times={name: setup.config.start_times for name, setup in setups.items()},
    )
    return simulation, decision


def apply_decision(sim: SimulationEngine, engine: DecisionEngine,
                   result: DecisionResult, snapshot: SimWarehouseDomain) -> None:
    """Apply a decision and record its accepted choice and timing."""
    started = perf_counter()
    sim.step(result, snapshot)
    engine.on_accepted(result, snapshot)
    engine.decision_tracker.on_commands(
        sim.state.current_time, snapshot.dynamic_warehouse_info.context.decision,
        result, snapshot, perf_counter() - started)


@dataclass(frozen=True)
class Prepared:
    """Both engines of a validated scenario configuration, with its source."""

    sim: SimulationEngine
    engine: DecisionEngine
    source: Source
    recorder: TraceRecorder
    facts: FactsRecorder

    def reset(self) -> None:
        """Load the initial state and queue the source's events."""
        self.sim.reset(hooks=[release(self.source)])


def prepare(cfg: DictConfig) -> Prepared:
    """Validate ``cfg`` and build its engines and source; nothing has run yet."""
    setups = check(cfg)
    source = build_source(OmegaConf.to_container(cfg.source, resolve=True),
                          Path(cfg.scenario_dir))
    recorder, facts = TraceRecorder(), FactsRecorder(source)
    sim, engine = _engines(cfg, setups, source, recorder, facts)
    return Prepared(sim, engine, source, recorder, facts)


def start(cfg: DictConfig) -> tuple[Prepared, SimWarehouseDomain | None]:
    """A new run at its initial state, or, with ``start_from``, a saved run with
    its pending decision and the events its source adds (casim.checkpoint)."""
    if cfg.get("start_from") is None:
        prepared = prepare(cfg)
        prepared.reset()
        return prepared, None
    prepared, snapshot = checkpoint.load(Path(cfg.start_from), Path(cfg.scenario_dir))
    resumed = getattr(prepared.source, "resumed", None)
    if resumed is not None:
        for event in resumed(OmegaConf.to_container(cfg.source, resolve=True),
                             prepared.sim.state.current_time):
            prepared.sim.add_event(event)
    return prepared, snapshot


def run(cfg: DictConfig) -> RunResult:
    """Own the loop of ``SimulationEngine.run``, ``on_trigger`` and ``step``."""
    prepared, snapshot = start(cfg)
    sim, engine, recorder = prepared.sim, prepared.engine, prepared.recorder
    output_dir = Path(cfg.experiment.output_dir)
    save_at = cfg.checkpoint.at if "checkpoint" in cfg else None
    until = cfg.get("until")
    while True:
        if snapshot is None:
            done, snapshot = sim.run()
            if done:
                break
        if until is not None and sim.state.current_time > until:
            break
        if save_at is not None and sim.state.current_time >= save_at:
            checkpoint.save(output_dir / checkpoint.FILE, prepared, snapshot)
            save_at = None
            if cfg.checkpoint.stop:
                break
        apply_decision(sim, engine, engine.on_trigger(snapshot), snapshot)
        snapshot = None
    write_outputs(sim, engine, output_dir, recorder, prepared.facts)
    reference = Path(cfg.scenario_dir) / REFERENCE_FILE
    if reference.exists() and cfg.get("start_from") is None and until is None:
        compare_with_reference(reference, cfg, output_dir)
    return RunResult(output_dir, recorder.digest(), len(recorder.trace))

# Forecasting and uncertainty in CASIM

Oct 13, 2026 · @Janik Bischoff

## Scope

This document records how forecasts and uncertainty would enter CASOP and CASIM. It is a proposal, not part of the current correction plan, and nothing in it has been checked against the code unless it says so. The revision-scopes design document defines the model this builds on: the layers, `PlanView`, commands, `to_commands`, `check`, the `SolutionRanker` and Powell's policy classes; its open point O18 points here. Implementation would start after Phase 7 of the correction plan, because the first step touches `StateInformation` and the data cards, which O15 restructures anyway.

## Truth and belief

In Powell's terms the state consists of the physical state, the information state and a belief about the future. `PlanView` holds only the plan. A forecast is belief, and it has a place already: `PlannerInformation` in `domain_models`, which `BaseWarehouseDomain` carries as `information` and the data card describes in its `information` section.

CASIM has to separate two things that are currently the same object. The arrival process of the workload generator is the truth of the emulator. The data card hands the same distribution to `AnalyticStochasticWaiting`, so that algorithm plans with oracle information. The separation needs three parts:

- the `StateAdapter` exposes the observed past as a typed `OrderHistory`, the orders that arrived within a lookback window that `StateInformation` declares;
- an invariant checks that no record in the history lies after `plan.time`;
- the planner's belief is a `PlannerInformation` variant produced by a forecasting stage, and the true distribution stays available only as an explicit `OracleInformation` variant, which gives a perfect-knowledge bound.

This makes experiments with a misspecified planner possible, for example a planner that assumes a Poisson process while the true arrivals come in bursts. Only an emulator can run them, because only an emulator knows the truth.

In the state model of the design document, s\_t = (W\_t, P\_t, B\_t), the belief is the third component, and it starts with simpler knowledge than a forecast: whether further orders can arrive. The branch carries this as an event (`OrderStreamClosed`) read as `input_closed`, which is sufficient and needs no belief machinery. The problem is its timing: both stochastic scenarios emit the event at the last order date, so policies learn at the last arrival that nothing follows, which is oracle information. Operationally closure is either announced in advance (an order cutoff, a truck departure) or not observable. Task 6.5 of the correction plan makes the timing a scenario parameter and labels the oracle variant. As for forecasts, whether closure is observable is a static property on the data card, and its current value is read at decision time.

## Types

The types live in ware\_ops\_algos, because algorithms consume them and a productive system needs them without CASIM. The sketch has not been checked against the current base classes.

```python
# domain_models/information.py
@dataclass(frozen=True)
class OrderHistory:
    records: tuple[OrderRecord, ...]   # arrival time, lines, due date; all <= now
    now: float

@dataclass(frozen=True)
class ForecastOrder:                   # its own type, not a subclass of Order
    arrival: float
    lines: tuple[OrderLine, ...]
    due_date: float | None

@dataclass(frozen=True)
class PointForecast(PlannerInformation):
    horizon: float
    orders: tuple[ForecastOrder, ...]

@dataclass(frozen=True)
class ScenarioSet(PlannerInformation):
    horizon: float
    seed: int
    scenarios: tuple[tuple[ForecastOrder, ...], ...]

# algorithms/forecasting/forecasting.py
class Forecasting(Algorithm):
    @abstractmethod
    def _forecast(self, history: OrderHistory, horizon: float, seed: int) -> PlannerInformation: ...
```

A `ScenarioSet` holds the scenarios as data instead of a sampler object. Luigi can cache it, the run log can store it, and every candidate of one decision is evaluated on the same draws (common random numbers). The first implementations of `Forecasting` would be `EmpiricalRate` (a Poisson rate from a sliding window), `SeasonalNHPP` (a piecewise-constant intensity by time of day) and `BootstrapScenarios` (resampling historical orders with their composition, without a distributional assumption). Learned probabilistic models such as quantile regression or DeepAR enter later as further subclasses with their own cards.

## Synthesis

This is the setting CLS-Luigi was built for: pipelines whose stages are chosen by what their inputs provide, as in AutoML. Composing a forecaster with an optimizer is the same synthesis problem as composing batching with routing. Forecasting becomes a subproblem of the problem classes that look ahead, and the information type on the data card decides which downstream stages are applicable: a deterministic anticipative algorithm requires a `PointForecast`, a stochastic algorithm requires a `ScenarioSet`, and `AnalyticStochasticWaiting` requires an arrival rate, estimated or oracle. The applicability mapping of CASOP thereby extends from the warehouse to the information about it.

The most useful single component is a conversion stage from `ScenarioSet` to `PointForecast` that takes the mean. With it, CoSy synthesizes a predict-then-optimize pipeline and a stochastic pipeline from the same forecaster, and their comparison in CASIM is an empirical measurement of the value of the stochastic solution. This is a natural experiment for a paper.

| Concern | Place | Form |
| --- | --- | --- |
| What is known about the future | `PlannerInformation` variants: stream distribution (exists), point forecast, scenario set | domain object on the data card |
| How a forecast is produced | subproblem `forecasting` with a `Forecasting` base class and cards (history length, seasonality, horizon) | algorithms, selected by the mapper |
| Which pipeline uses which forecast | CoSy composes forecasting and optimization | synthesis |
| When the forecast is refreshed | a pipeline stage, recomputed per decision from the history in the snapshot | no decision of its own, because commands change the plan, not the belief |

Fitting and prediction should be separate tasks. Fitting is a Luigi task whose output is a model artifact, cached and retrained per day or shift; prediction is a cheap stage per decision that takes the history as input. Whether cosy-luigi handles per-decision targets without noticeable overhead has not been checked; if it does not, prediction runs in-process and Luigi only manages fitting. Forecasts that depend on the decision itself do not fit a pipeline stage, because the forecast would then depend on the plan.

## Consumers

Three consumers use the belief, from the cheapest to the most ambitious. First, `AnalyticStochasticWaiting` reads its arrival rate from the estimated belief instead of the true rate on the data card; this is the smallest real application. Second, the `SolutionRanker` evaluates candidates over scenarios. Third, stochastic algorithms in ware\_ops\_algos optimize a statistic over scenarios inside their own search, which is the position Sellmann argues; a scenario-based batching algorithm would be the first.

For the ranker, the interface and the rule stay as they are, the minimum over the validated candidates; only its objective changes. Today the objective is the candidate's own objective value plus μ times its change to the plan. The scenario objective of candidate x in snapshot s is

```latex
J_\rho(x \mid s) = \rho\Big( c(x) + \hat{C}\big(s \oplus x, \xi_1; \pi_b\big), \dots, c(x) + \hat{C}\big(s \oplus x, \xi_N; \pi_b\big) \Big) + \mu \, \Delta(x, s), \qquad \xi_i \sim B(s)
```

where s ⊕ x is the post-decision plan, B(s) the belief given by a `ScenarioSet`, π\_b a base policy that serves the sampled future orders, Ĉ the resulting KPI, ρ the statistic and Δ the change to the plan. With N = 1 and the point forecast, this is predict-then-optimize at the selection step. With π\_b a cheap insertion heuristic it is the expectation algorithm of online stochastic combinatorial optimization; with π\_b the configured pipelines it is a rollout, whose cost is the number of candidates times N times one simulated horizon. Because Ĉ needs only a `PlanView`, the evaluator and π\_b could live in ware\_ops\_algos, and the ranker would only compose them.

The ranker variant is weaker than the third consumer. The deterministic pipelines still generate the candidates, and the uncertainty enters only when one of them is selected; if no candidate hedges, for example by keeping capacity free for likely arrivals, the ranker cannot create one.

Across decisions, the policy parameters θ (k of wait-k, μ, `within_s`, `horizon_s`, `every_s`) are tuned by simulating many seeds of a scenario distribution in CASIM and optimizing a risk statistic over the KPIs, with Seeker or an algorithm configurator such as SMAC or irace. This belongs to an experiment layer above CASIM, not to the engine. Historical days can serve as scenarios by bootstrapping.

## Forecasts and commands

Forecast orders raise two different questions, and each belongs to a different component. The first is on the input side: may an algorithm run on this information? That is applicability, and it goes through the algorithm-domain mapping as everything else does. An algorithm whose card requires a `ScenarioSet` is applicable only if the data card of the decision provides one, which a forecasting stage in the same pipeline can do. The mapping checks cards against data cards; it never sees a solution.

The second is on the output side. An anticipative algorithm plans in a lookahead model that contains expected future orders. Suppose orders A and B are buffered at t = 0, and the forecast says an order C will arrive at t = 60 close to A's locations. The lookahead plan may then be: tour 1 with A and C, starting at t = 60, and tour 2 with B, starting now. Tour 1 contains an order that does not exist yet, but it is not meant to be executed. It is the algorithm's reason for a decision about now: release B, and keep A in the buffer until about t = 60. In Powell's terms, a lookahead policy solves a model over several stages and implements only the decision of the first stage; with scenarios, that first-stage decision must be the same in every scenario.

Forecast orders therefore never need to leave the algorithm. The algorithm translates its lookahead plan into what it returns to the engine: tours of real orders and, where the plan waits for an expected order, a `Wait` with `reconsider_at`, which the commitment policy already handles. `to_commands` and `check` never see a forecast order. The separate type `ForecastOrder` only guarantees this: a solution type that accepts `Order` cannot carry one, so a forgotten translation fails the type check instead of reaching the warehouse, and `check(commands, plan)` remains the runtime net for an order unknown to the plan.

## Theoretical foundations

Two lines of work differ in where uncertainty is handled. In predict-then-optimize, a forecaster produces a point estimate and a deterministic model plans with it; the uncertainty ends at the interface. Decision-focused learning keeps this chain but trains the forecaster on the cost of the decisions it induces (Elmachtoub and Grigas 2022; Mandi et al. 2024), and prescriptive analytics learns decisions from data with weights from the predictive model (Bertsimas and Kallus 2020). The line argued by Meinolf Sellmann and his company InsideOpt moves the uncertainty into the optimization: forecasters produce posterior distributions, the solver optimizes a statistic over many scenarios (mean, quantile, conditional value at risk), and the planner chooses a trade-off between risk and expected reward. Its solver Seeker is simulation-based and often optimizes policy parameters rather than the decisions themselves. Sellmann (2026) states the argument in OR/MS Today: optimizing for a single point forecast overfits the chosen scenario, a forecast cannot be adjusted so that risk and expected performance are controlled at the same time, and the uncertainty evaluation therefore has to be embedded in the search.

The theoretical reason why a point forecast is insufficient comes from stochastic programming, not from Sellmann's papers. Let f(x, ξ) be the cost of plan x under realization ξ and x\_EV the plan that is optimal for the point forecast E\[ξ\]. If f is nonlinear in ξ, which holds for waiting, batching and tardiness, then f(x, E\[ξ\]) differs in general from E\[f(x, ξ)\] (Jensen's inequality), and the value of the stochastic solution (Birge 1982) measures the loss:

```latex
\mathrm{VSS} = \mathbb{E}\big[f(x_{EV}, \xi)\big] - \min_x \mathbb{E}\big[f(x, \xi)\big] \geq 0
```

Scenario-based optimization replaces the expectation by a statistic ρ over N sampled scenarios:

```latex
\min_x \; \rho\big(f(x, \xi_1), \dots, f(x, \xi_N)\big)
```

With ρ the sample mean this is sample average approximation, whose optimal values and solutions converge to those of the true problem as N grows (Kleywegt, Shapiro and Homem-de-Mello 2002). With ρ the conditional value at risk the problem stays convex in the loss and can be written as a linear program over the scenarios (Rockafellar and Uryasev 2000).

The two CASIM levels have different anchors. Within a decision, the scenario objective of the ranker corresponds to the expectation algorithm of online stochastic combinatorial optimization (Bent and Van Hentenryck 2004; Van Hentenryck and Bent 2006) and to rollout over a restricted candidate set (Bertsekas, Tsitsiklis and Wu 1997; Goodson, Thomas and Ohlmann 2017). Kuhlemann, Sellmann and Tierney (2019) address scalable stochastic optimization with scenario generation and counterfactuals on the stochastic knapsack problem; its abstract was not accessible, so its relation to CASIM is open. Across decisions, stochastic offline programming (Malitsky and Sellmann 2009, 2010) tunes the choices of an algorithm offline over a distribution of instances, which is the formal counterpart of tuning waiting thresholds, μ and commitment rules over sampled workloads with CASIM as the evaluator. ISAC (Kadioglu, Malitsky, Sellmann and Tierney 2010), built on the configurator GGA (Ansótegui, Sellmann and Tierney 2009), tunes parameters per cluster of instance features, which corresponds to choosing θ from `decision_features` and to the per-instance pipeline choice of CoSy. Ansótegui, Sellmann, Shah and Tierney (2021) study black-box optimization with very few function evaluations, the relevant regime when each evaluation of θ is a full simulation run. The AI4TSP competition (Bliek et al. 2023, with Sellmann as co-author) is a precedent for the role of CASIM: a stochastic orienteering problem with an open simulator as benchmark for learned and surrogate-based policies.

Verified by reading: Sellmann 2026 and the AI4TSP abstract. Verified only as bibliographic records: Kuhlemann et al. 2019, Malitsky and Sellmann, ISAC, GGA and Ansótegui et al. 2021; their content summaries come from knowledge and titles. Cited from knowledge without opening: Birge, Kleywegt et al., Rockafellar and Uryasev, Bent and Van Hentenryck, Bertsekas et al., Goodson et al., Elmachtoub and Grigas, Mandi et al., Bertsimas and Kallus.

## Productive use

The `planning` contract, the cards, the mapper, CoSy and the forecasting stage do not depend on CASIM. By the design, `DecisionEngine.on_trigger(state_snapshot)` does not depend on the `SimulationEngine` either; this holds in the design document and has not been checked in the code. A productive system needs two adapters. An event adapter translates warehouse events (order created, pick confirmed, tour started) into the process events that `apply` already emits, over MQTT, REST or OPC UA, depending on what the warehouse management system offers. A command sink writes commands such as pick-list releases to the system's interface after `check` and the invariants have passed.

Between the two, CASIM runs as a digital twin that mirrors the warehouse state, and its triggers, conditions, `StateAdapter` and forecasting stay unchanged. The rollout then has four stages:

1. replay of recorded days, an offline emulation in which forecasts are scored by the cost of the decisions they induce;
2. shadow operation, in which decisions are computed live but not applied and are compared with what the warehouse did;
3. advisory operation, in which a dispatcher confirms each command;
4. closed loop.

In every stage CASIM remains the place where policies are tuned and verified before they reach the warehouse. Forecast quality is measured with proper scoring rules (pinball loss, CRPS) for diagnosis, but the criterion is the decision cost in CASIM, which is the lesson of decision-focused learning.

## Build order

Each step is usable on its own.

1. Truth and belief: `OrderHistory` in the snapshot, the no-leakage invariant, and `OracleInformation` for the current use of the true distribution.
2. The `Forecasting` base class with `EmpiricalRate` and `BootstrapScenarios`, and `AnalyticStochasticWaiting` on the estimated rate.
3. The CoSy components and the mean conversion, then the experiment comparing point and scenario pipelines.
4. The scenario objective of the ranker.
5. The replay adapter, then shadow operation.

## Sources

- [Sellmann 2026: Beyond the Bounds: Learning to Optimize for Impact, OR/MS Today](https://pubsonline.informs.org/do/10.1287/orms.2026.02.16/full/)
- [InsideOpt: Seeker for sequential decision problems](https://insideopt.com/blogs/news/seeker-for-sequential-decision-problems)
- [InsideOpt: We OR folks believe we support making better decisions. Do we?](https://insideopt.com/blogs/news/why-or-is-in-the-rut-it-is-in)
- [Kuhlemann, Sellmann and Tierney 2019: Exploiting Counterfactuals for Scalable Stochastic Optimization, LNCS (CP 2019)](https://ris.uni-paderborn.de/record/14890)
- [Malitsky and Sellmann 2010: Stochastic Offline Programming, Int. J. on Artificial Intelligence Tools 19(4)](https://doi.org/10.1142/S0218213010000236); conference version ICTAI 2009
- [Kadioglu, Malitsky, Sellmann and Tierney 2010: ISAC, Instance-Specific Algorithm Configuration, ECAI 2010](https://dl.acm.org/doi/10.5555/1860967.1861114)
- [Ansótegui, Sellmann and Tierney 2009: A Gender-Based Genetic Algorithm for the Automatic Configuration of Algorithms, CP 2009](https://pub.uni-bielefeld.de/record/2958256)
- [Ansótegui, Sellmann, Shah and Tierney 2021: Learning to Optimize Black-Box Functions with Extreme Limits on the Number of Function Evaluations, LNCS 12931](https://portalrecerca.udl.cat/documentos/64ad4b237340c15e5130940b)
- [Bliek et al. 2023: The First AI4TSP Competition: Learning to Solve Stochastic Routing Problems, Artificial Intelligence 319](https://arxiv.org/abs/2201.10453)
- Cited from knowledge, not opened: Birge 1982, Mathematical Programming 24; Kleywegt, Shapiro and Homem-de-Mello 2002, SIAM J. Optimization 12(2); Rockafellar and Uryasev 2000, J. of Risk 2(3); Bent and Van Hentenryck 2004, Operations Research 52(6); Van Hentenryck and Bent 2006, Online Stochastic Combinatorial Optimization, MIT Press; Bertsekas, Tsitsiklis and Wu 1997, J. of Heuristics 3; Goodson, Thomas and Ohlmann 2017, EJOR 258; Elmachtoub and Grigas 2022, Management Science 68(1); Mandi et al. 2024, JAIR 80; Bertsimas and Kallus 2020, Management Science 66(3).

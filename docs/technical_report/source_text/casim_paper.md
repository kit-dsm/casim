# Page 1

Proceedings of the 2026 Winter Simulation Conference
V . Ramamohan, A. Djanatliev, M. Fakhimi, C. Krejci, C. Ruiz Martin, B. S. Onggo, and N. Mustafee, eds.
CASIM: CONTEXT-A W ARE SIMULATION IN W AREHOUSE OPERATIONS
Janik Bischoff1, Anne Meyer 1, Uta Mohring 2, Jonas Koreis 3, and Lennart Kunze 3
1Institute for Information Management in Engineering, Karlsruhe Institute of Technology, Karlsruhe,
GERMANY
2Professorship of Services and Operations Management, Department of Business Administration,
University of Zurich, Zurich, SWITZERLAND
3Institute of Production and Supply Chain Management, Technical University of Darmstadt, Darmstadt,
GERMANY
ABSTRACT
We present CASIM, an open-source framework for context-aware simulation and decision making in
warehouse operations. It combines event-based warehouse simulation with pipeline synthesis that allows
for the execution of applicable algorithm pipelines based on problem type, algorithm requirements, and
warehouse context. The framework is tested on the picking process of a European grocery retailer. The
results show that routing performance has limited impact on final completion time, and the dock-capacity
condition acts myopically rather than as a hard capacity constraint. This shows how CASIM can evaluate
decision methods in the operational context in which they are executed, rather than as isolated optimization
components. CASIM is released as open-source at https://github.com/kit-dsm/casim.
1 INTRODUCTION
Warehouses are no longer passive buffers in supply chains; when configured and controlled effectively,
they support reliable and cost-efficient order fulfillment (Boysen and de Koster 2025). In picker-to-
parts warehouses, this requires coordinating several interrelated decision problems. Theitem assignment
problemdetermines from which storage location each product is picked, which is non-trivial in scattered
storage (Boysen and de Koster 2025; Heßler and Irnich 2024); theorder batching problemgroups orders
into sets to be retrieved in a single picker tour (Henn et al. 2010; Muter and Öncan 2015; Pinto et al. 2023);
thepicker routing problemdetermines the visiting sequence and path through the warehouse (Weidinger
et al. 2019); and thepicker scheduling problemallocates and sequences batches across pickers (van Gils
et al. 2019; Pardo et al. 2024).
Which of these subproblems are solved together, which algorithms are applicable, and when decisions
are taken depends on the warehouse context. Manual warehouses may require routing strategies that pickers
can memorize and follow, whereas navigation-guided or automated systems can execute less intuitive paths.
Similarly, single-picker systems do not require picker scheduling. Taxonomies such as Pardo et al. (2024)
classify order batching problem variants by their setting, objective, and the subproblems considered, but
do not specify how these decisions are embedded into the operational process of a particular warehouse.
This becomes visible in online settings, where decisions are taken as information and resources become
available. To handle uncertain arrival times, waiting strategies for order batching delay decisions based
on elapsed time, the number of arrived orders, or picker availability; Gil-Borrás et al. (2020a) provide an
extensive comparison for a single-picker setting. Figure 1 abstracts one common configuration: a variable
time-window strategy that delays batching, routing, and sequencing until a threshold number of orders has
arrived, after which a solution is generated and committed. Other strategies differ in how solutions are
released and to what degree they can be changed. For example, Henn (2012) release all batches if multiple
batches are formed, but delay a single batch to a calculated release time; until picking starts, it can be
reconsidered when new orders arrive.

---

# Page 2

Bischoff, Meyer, Mohring, Koreis, and Kunze
Item Assignment Scheduling
t
Order Batching Routing
Return RoutingFiFo Batching Due Date 
Scheduling
Threshold reached?
Waiting 
Strategy
Fixed 
Problem
Class
Fixed 
Algorithm
Pipeline
Fixed 
Operational
Context
Figure 1: Simplified visualization of a typical online problem configuration. A waiting policy based on
accumulated orders triggers the solver once the threshold is reached. The resulting solution, or part of it, is
committed to the state. The problem class, operational context, and algorithms are defined by the studied
setting.
Re-planning of solutions is also considered by other authors. Lorenz et al. (2025) reoptimize a joint
order batching, routing, and sequencing problem on each order arrival, either only when the picker returns
to the depot or already during an active tour, depending on whether the picker uses a manual pushcart
or a robotic cart. They thus never fully commit a solved plan but allow for it to be changed. Dauod
and Won (2022) replan on order arrival, on picker availability, or disruptions, with the constraint that a
new optimization cannot start while another is still running. In Khan et al. (2024), the online problem
of Zalando is reduced to a sequence of offline formulations solved periodically. The authors consider the
order selection as an additional subproblem and release orders based on the capacity of items that can be
handled by the available workforce.
Together, these studies show that warehouse decision making depends not only on the optimization
method, but also on the warehouse context and its operational embedding. In practice, different combinations
of subproblems are solved at varying stages of the fulfillment process, triggered by different events and
conditions, and varying requirements in terms of state information. Solutions may come from a Warehouse
Management System (WMS), human planners, or optimization services, may be fixed for a shift or
reoptimized as the shift progresses. What is missing is a holistic, configuration-based approach that
combines these choices with a mechanism to compose applicable solution pipelines for the resulting
context-specific subproblems.
To address this gap, we present CASIM, an open-source framework for context-aware simulation and
decision making in warehouse operations. CASIM makes thedecision infrastructureof picker-to-parts
systems configurable through five properties: (1) the combination of subproblems considered and the
corresponding algorithms used, (2) the events that trigger a decision, (3) the conditions that must hold
before solving, (4) the state information available to the solver, and (5) the components of the solution
that are committed to the operational state. CASIM further supports context-aware pipeline synthesis to
compose and select applicable algorithm combinations based on the problem class, warehouse context, and
configured objective.
To demonstrate CASIM we apply it to the picking process of a European grocery retailer. The released
implementation also reproduces the waiting strategy of Henn (2012), illustrating how CASIM can represent
waiting; we omit this benchmark from the paper for brevity. In the retailer setting, batching decisions are
produced by a WMS before the shift, while routing and picker scheduling decisions are taken online during
execution. Moreover, the process is constrained by the capacity of the outbound dock, which determines
whether tours may be released.

---

# Page 3

Bischoff, Meyer, Mohring, Koreis, and Kunze
We compare five routing heuristics with a configuration that selects the currently best routing pipeline
under a tour-makespan objective, while keeping batching, scheduling, commitment policy, and dock capacity
fixed. The results show that the effect of routing performance depends on the active bottleneck.
The remainder of this paper is structured as follows. Section 2 reviews relevant literature. Section 3
presents CASIM and its core components. Section 4 introduces the grocery retailer use case. Section 5
presents the experimental evaluation. Section 6 concludes with a summary and directions for future work.
2 RELATED WORK
Configurable simulation environments exist, but not for the full decision infrastructure of picker-to-parts
warehouses. We review related work on dynamic warehouse simulation and automated pipeline synthesis.
2.1 Simulation Frameworks for Warehouse Operations
Work on online order batching and picker routing uses simulation to evaluate decisions under dynamic
order arrivals. Gil-Borrás et al. (2020b) present an orchestration method in which a simulation runs while
orders arrive and a GRASP batching algorithm is executed on each order arrival. When the picker becomes
available, a formed batch is assigned and executed. The setting considers a single picker, and the simulation
models only the tour durations while the operational process itself is not represented. The implementation
is not publicly available. Dauod and Won (2022) propose a dynamic order picking framework in which
batches and picker sequences are replanned on urgent order arrivals, on picker availability, or on reported
disruptions. The replanning operates on a joint order batching and sequencing formulation solved via tabu
search, with picker-to-picker congestion in narrow aisles modeled as part of the objective. The framework
is evaluated in a simulated environment that the authors built for this purpose but did not publish.
Configurable open-source simulation frameworks exist for adjacent operational settings. FabricatioRL
provides an RL-compatible discrete-event simulation framework for production scheduling and supports
benchmarking scheduling agents and decision rules (Rinciog and Meyer 2021). The underlying software
framework was extended to SLAPStack. SLAPStack addresses autonomous block-stacking warehouses
and provides a discrete-event simulation environment to evaluate storage-location assignment and unit-
load selection strategies (Pfrommer et al. 2022). For robotic mobile fulfillment systems, RAWSim-O
enables the study of interrelated decision problems, including pod selection, task assignment, and path
planning (Merschformann et al. 2018). These frameworks are configurable and extensible within their domain
with respect to algorithms, state representation and underlying simulation. CASIM differs by focusing on
picker-to-parts warehouse operations and by making the decision infrastructure itself configurable through
problem classes, triggers, conditions, state representations, solvers, and commitment policies.
2.2 CLS and Data Pipeline Synthesis
Automated synthesis of software families offers an alternative to selecting from a fixed algorithm portfolio.
The Combinatory Logic Synthesizer (CLS) (Bessai et al. 2014) composes software from a repository of typed
components: each component is annotated with a type encoding both its interface and its domain-specific
applicability conditions, and given a target specification, CLS enumerates the full set of valid compositions
that satisfy the target. The approach has been applied across several domains. Winkels et al. (2024) and
Mages et al. (2022) synthesize structural variants of discrete-event simulation models for material flow
systems, wrapping machines, conveyors, and cells as typed components and enumerating valid factory
configurations from them. Kallat et al. (2021) apply the same idea to block-stacking warehouses. Mäckel
et al. (2021) build a CLS repository of constructive heuristics and dispatching rules for flow-shop and
job-shop scheduling, with intersection types used to match algorithm applicability against the machine
environment of a given problem instance. CLS-Luigi (Meyer et al. 2025) extends this line of work by
combining CLS with the Luigi workflow tool (Bernhardsson and Freider 2026), enabling the synthesized
compositions to be executed as directed acyclic graphs with cached intermediate results. Unlike earlier CLS

---

# Page 4

Bischoff, Meyer, Mohring, Koreis, and Kunze
applications, CLS-Luigi composes algorithms from different areas to allow data pre-processing, learning,
decision-making to be considered in end-to-end pipelines and can reuse intermediate results across them
via a caching mechanism. Recently, this approach was extended with CoSy-Luigi (Chaumet and Meyer
2026). The Context-Aware Synthesis of Optimization Pipelines (CASOP) framework uses data cards,
algorithm cards, and a problem taxonomy to synthesize applicable warehouse optimization pipelines using
CLS-Luigi (Bischoff et al. 2026).
CASIM embeds this synthesis mechanism into a configurable, event-driven picker-to-parts warehouse
simulation.
3 CASIM
CASIM is a framework for context-aware simulation and decision making in warehouse operations. It
embeds the configurabledecision infrastructuredefined in Section 1 into an event-driven warehouse
simulation. For each problem class, CASIM specifies the trigger events, conditions, state adapters, solvers,
and commitment policies that determine when a decision is taken, which state is exposed, how the problem
is solved, and how the selected solution is committed. Figure 2 illustrates the resulting architecture. The
SimulationEnginemaintains the mutable warehouse state, owns the event heap, and advances the
simulation in time. When a registered trigger event is processed, a problem-specificStateAdapter
extracts a state representation and aConditionPolicychecks whether the decision should be invoked.
If the condition is met, theDecisionEnginecalls the solver configured for the active problem class.
The selected solution is then passed to aCommitmentPolicy, transformed into process events, and
inserted back into the event heap.
Item Assignment SchedulingRoutingOrder Batching
Data S-Shape EDD
Data S-Shape LPT
Solution 
RankerWMS Optimization
ServiceSolvers
Simulation 
Engine
Decision 
Engine
Commitment
Policy
Trigger
Condition
State Adapter
CoSy-Luigi
Figure 2: Architecture of CASIM. TheSimulationEngineadvances the event-driven warehouse
simulation and maintains the mutable system state. Registered trigger events activate problem-class-
specific decision logic through aStateAdapterandConditionPolicy. TheDecisionEngine
calls the configured solver, and theCommitmentPolicyconverts the selected solution into process
events that are inserted back into the simulation.
TheDecisionEngineseparates the decision interface from the implementation of individual algo-
rithms. For each problem class, it may invoke a configured solver. In the current implementation, CASIM
provides aCoSy-Luigi-based pipeline-synthesis solver that composes executable algorithm pipelines
from contextually applicable components. Applicability is determined from the active problem class, the
warehouse context, and the requirements of the available algorithms. ASolutionRankerselects the
best solution based on a configured objective.

---

# Page 5

Bischoff, Meyer, Mohring, Koreis, and Kunze
CASIM is implemented in Python 3.13, published as open source, and available at https://github.com/
kit-dsm/casim. The following sections describe the core framework components: event management and
state in Subsection 3.1, theSimulationEnginein Subsection 3.2, and theDecisionEnginein
Subsection 3.3. A full implementation description is beyond the scope of this paper.
3.1 Event Management and State
CASIM is event driven. This design mirrors the way warehouse software systems typically interact with
operational processes: order arrivals, picker availability, WMS releases, tour starts, tour completions, and
truck departures occur at discrete points in time and may lead to follow-up actions. The event-driven
design also provides a clean interface between the simulation of warehouse operations and the invocation
of decision-making procedures.
CASIM provides a set of core events and state managers for order fulfillment processes, but both
are extensible. Users can define additional event types, state managers, and reset hooks to represent
warehouse-specific processes.
3.1.1 Domain Model
We use the domain model introduced with CASOP and implemented in theware_ops_algosrepos-
itory (Bischoff et al. 2026). It consists of five domain objects and adata card. TheLayoutDomain
represents the physical warehouse structure, including a graph representation. TheArticlesDomain
andStorageDomaindescribe the stocked articles and their storage locations. TheResourcesDomain
describes available resources, such as pickers, together with parameters including walking speed, pick time,
and setup time. TheOrdersDomaincontains customer orders and their order lines. These objects are
grouped in aWarehouseDomain. Each domain object may be annotated with a domain type, such
as a conventional or unconventional layout. Thedata cardis used to describe semantic properties of a
warehouse setting. It records the domain types, available features, active problem class, and optimization
objective. These annotations are used by the decision layer to determine which algorithm pipelines are
applicable in the current warehouse context.
Problem classes are defined through a user-specified taxonomy that maps each class to the subproblems
it comprises. Thus it specifies which algorithmic components are required for a given problem class.
Solutions produced by algorithms inware_ops_algosare represented asSolutionObjects.
The most important solution object for the simulation is theRoute, which specifies both the pick sequence
and the physical path through the warehouse.
3.1.2 State
The mutable simulation state is held in aStateobject and organized into dedicated managers. Static infor-
mation, such as layout and storage data, is exposed through theLayoutManagerandStorageManager.
Dynamic resource information is maintained by theResourceManager, which tracks picker locations,
availability, and resource parameters. TheOrderManagermaintains two buffers: anorder_buffer
for individual orders that have arrived but have not yet been batched, and apick_list_bufferfor
pick lists that have been created and are waiting for routing or scheduling.
TheTourManagermaintains tours that are planned, assigned, scheduled, or currently executed. A
tour wraps aRoutein aTourPlanningStateobject containing the associated pick list, fulfilled order
numbers, assigned picker, execution cursor, and, if available, planned start and end times. CASIM extends
the staticWarehouseDomainwith aDynamicInfoobject that stores dynamic simulation information.

---

# Page 6

Bischoff, Meyer, Mohring, Koreis, and Kunze
3.1.3 Events
Events represent the dynamic processes of the simulated warehouse. They are stored in a min-heap
maintained by theSimulationEngineand ordered by scheduled time. Each event implements a
handle(state)method that updates the simulation state and may return follow-up events to be inserted
into the heap.
CASIM distinguishes between operational events and process events. Operational events represent
physical or organizational processes in the warehouse, such as order arrivals, picker availability, tour
execution, and truck departures. For example, anOrderArrivaladds an order to the order buffer,
aPickerArrivalmarks a picker as available, and a sequence ofTourStart,TravelEvent,
NodeArrival,PickComplete, andTourEndevents executes a picking tour. At the end of a tour,
the picker is queried for the next assigned tour; if none is available, the picker becomes idle.
Process events connect decision outputs to operational execution. Each solution type produced by
theDecisionEnginehas a corresponding process event. For example, aSchedulingDoneevent
receives a scheduled job containing a route, picker assignment, and start and end times. It creates the
correspondingTourPlanningState, registers it in theTourManager, and, if the assigned picker is
free, emits aPickerTourQueryto initiate execution.
3.2 Simulation Engine
TheSimulationEnginemanages the event heap, maintains access to the simulation state, and advances
the simulation clock. Decision making is not hard-wired into event handling. When a registered trigger
event occurs, the engine invokes the decision interface through three problem-specific components: a
triggering event, aStateAdapter, and aConditionPolicy.
A run begins withreset(), which constructs the initialStatefrom the loadedWarehouseDomain.
User-defined reset hooks then initialize warehouse-specific processes by populating the initial state and event
heap. For example, hooks may insert order arrivals, picker arrivals, WMS releases, or truck departures.
During the main loop, the engine repeatedly removes the next event from the heap, advances the
simulation time, and calls the event’shandle(state)method. The returned follow-up events are
inserted into the heap. If the processed event type is registered as a trigger for a problem class, the engine
constructs a problem-specific snapshot using the correspondingStateAdapter. This snapshot exposes
only the state information required by the active decision problem.
AConditionPolicythen evaluates whether the decision should be invoked. Conditions are
evaluated on the adapted snapshot and may represent, for example, that at least a given number of orders is
available, at least one picker is free, at least one pick list is waiting, or a capacity threshold is not exceeded.
If the condition does not hold, the trigger is ignored and the simulation continues. If it holds, the snapshot
is passed to theDecisionEngine.
TheDecisionEnginereturns a selected solution and the process events required to commit it. The
SimulationEnginethen calls thecleanup_state()method of the correspondingStateAdapter.
This removes objects that were consumed by the decision, such as orders absorbed into a batch or batches
assigned to scheduled tours. Finally, the returned process events are inserted into the heap and the simulation
resumes. The run terminates when the event heap is empty or another stopping criterion is met.
3.3 Decision Engine
TheDecisionEngineis responsible for solving active decision problems. It is configured per problem
class. For each problem class, the configuration specifies a solver, an objective or ranking rule, and a
commitment policy. When invoked by theSimulationEngine, theDecisionEnginereceives the
adapted state snapshot, calls the solver associated with the active problem class, selects a solution, and
passes the solution to the configured commitment policy.

---

# Page 7

Bischoff, Meyer, Mohring, Koreis, and Kunze
This design separates the decision interface from the implementation of individual algorithms. Typical
solvers may be a fixed combination of heuristics, exact optimization models, an external decision service,
or a WMS. CASIM adds a further solver type: a context-aware pipeline-synthesis solver. This is useful
because warehouse decision problems are not always fixed linear chains. Batching and routing, for example,
may be solved sequentially, or by an integrated model. Solvers may also need to combine data from orders,
resources, layout, storage, articles, dynamic warehouse state, and external decisions such as WMS-generated
pick lists. The current implementation provides this solver asCoSySolver.
Context-aware pipeline synthesis withCoSySolverCoSySolversynthesizes valid algorithm
pipelines for the active problem class, executes them, and ranks their results. We adopt the approach for
context-aware pipeline synthesis introduced in CASOP, and apply it to the online simulation setting (Bischoff
et al. 2026).CoSySolverimplements this mechanism with CoSy-Luigi, which combines CoSy with
Luigi. It takes a repository of typed components and a target component, and searches for combinations
of components that can produce this target. Luigi executes the resulting combinations as directed, acyclic
task graphs, called pipelines. In CASIM, the component repository contains task implementations for
warehouse decision problems. These tasks wrap algorithm implementations fromware_ops_algos,
for example item-assignment, batching, routing, sequencing, and scheduling. Other tasks load the adapted
simulation state, or aggregate results. A target such as batching, routing, or routing-and-scheduling is
represented by a terminal aggregation task. Starting from this target,CoSySolveruses CoSy to query
for valid pipelines that can produce the required solution object. Luigi then executes these task graphs and
caches intermediate results.
CoSy-Luigi allows users to add constraints to a query. We use this to implement the domain-algorithm
mapping procedure of CASOP. The search space is restricted to pipelines whose components are applicable
to the active problem class and whose algorithm requirements match the available warehouse data. We
implement two main constraints. First, problem class constraints check if a component fits the active problem
class defined in the taxonomy. A second constraint compares algorithm requirements from algorithm cards
with the data card, for example layout type, order features, resources, storage, or article data.
When theDecisionEnginecallsCoSySolver, the adapted simulation state is stored as the
dynamic input for the pipeline.CoSySolverconfigures the terminal task for the active problem class,
queries CoSy-Luigi for valid pipelines, executes them with Luigi, loads the resulting solution objects, and
ranks them with the configured objective. The selected solution is returned to theDecisionEngineand
passed to the commitment policy.
CoSySolvermakes the decision layer extensible. New algorithms can be added by implementing
task components aroundware_ops_algosmethods, annotating their requirements in algorithm cards,
and adding them to the CoSy-Luigi component repository. They then become available whenever their
inputs, outputs, constraints, and context requirements match the active decision problem.
Commitment policy.A solver may produce more solution elements than should be executed
immediately. CASIM represents this through aCommitmentPolicy. The policy receives the selected
solution and determines which parts are converted into process events and inserted into the simulation. For
example, a batching decision may be committed completely by creating all resulting pick lists, while a
routing and scheduling solution may commit only the first scheduled job and leave later jobs uncommitted.
This also allows for the implementation of waiting strategies that may decide to also postpone the release
of formed batches. An example of this usage is shown in the implementation.
4 USE CASE DESCRIPTION
The implemented CASIM framework can be applied to a wide range of literature instances. As an example
the released implementation contains the online order-batching benchmark presented in Henn (2012),
illustrating how waiting strategies can be represented in CASIM. We further apply CASIM to a grocery-
retailer picking process to demonstrate its use in a real operational setting, which we will detail in the
following section.

---

# Page 8

Bischoff, Meyer, Mohring, Koreis, and Kunze
4.1 Operational Context
Our partner operates a distribution warehouse in the south-western region of Germany. Aisles are approx-
imately 50 meters long and 3.85 meters wide; storage locations within an aisle are 0.8 meters apart, and
moving between aisles requires 15 meters of travel. Storage is organized by demand frequency, product
category, and handling characteristics of the stacking requirements of the pallet building process. The
order in which pickers traverse the warehouse is determined by the stacking requirements of the customer
pallets. Pickers are assigned to zones by a supervisor at the start of a shift, and the assignment is fixed for
the duration of the shift. We consider one zone of the warehouse with eight aisles in a two-block parallel
aisle layout. Several pickers operate in parallel, each picking different subsets of the same active customer
orders in their zone. The pickers operate industrial trucks with forks that can be operated manually or
driven and can accommodate up to two pallets. The picking process is as follows. A picker selects an
industrial truck, logs in, and begins with picking the first order. Picking orders are generated by a WMS,
which also prioritizes them based on the staging time at which the goods must be available at the outbound
dock for loading based on truck departures. Customer orders for a given delivery day are received by
10:00 PM two days ahead, transferred to the WMS at 2:00 AM the following morning, and processed into
batches by 3:00 AM. Picking starts at 7:00 AM and continues throughout the shift.
4.2 Assumptions and Setup
We use 24 pickers, which corresponds to the number of pickers that were available at shift start on the
considered day. Pickers are modeled homogeneously. We use fixed parameters to model picker speed and
time per pick. Based on our partner’s observation we set these to 12 km/h and 19 seconds respectively.
Each tour is preceded by a setup time of 215 seconds.
Two aspects of the retailer setting are not directly observable in the available data and are therefore
estimated from history. First, the dock capacity of the dry-goods zone is estimated as the peak concurrent
pallet count observed across six days, assuming that a pallet remains staged for three hours between pick
completion and goods issue. This yields a dock capacity limit of 98. Second, exact truck assignments are
not available. We therefore estimate outbound departures by evaluating the completion times of the last
picks of the historical batches and binning them, with an offset of 15 minutes, into 30-minute intervals.
User-defined reset hooks seed the initial event heap for the retailer process. They load the order stream,
register the dock capacity, schedule theWMSRunandShiftStartevents, add onePickerArrival
per picker at shift start, and insertTruckDepartureevents according to the estimated departure times.
5 EXPERIMENTS
The experiment shows how CASIM represents the grocery-retailer process in a configurable way. Batching
is performed before the shift, while routing and picker scheduling are decided online during execution.
5.1 CASIM Configuration
Figure 3 shows the CASIM configuration. Thesimulation_engineblock specifies theStateAdapter,
triggers, andConditionPolicyper problem; thedecision_engineblock specifies the solver and
CommitmentPolicy. The problem can be characterized as an order batching, picker routing and schedul-
ing problem (OBRSP). We decompose this into two problems, the order batching problem (OBP) and the
picker routing and scheduling problem (ORSP). OBP is the pre-shift WMS batching step that handles the
item assignment and batching of orders.WMSRunreleases batches andCommitAllPolicycommits
the full solution. OBP is fixed to FiFo batching and Greedy Item Assignment. ORSP handles routing and
scheduling. An ORSP decision is made only ifNbrPickersCondition,NbrBatchesCondition,
andDockCapacityConditionall hold, i.e., at least one picker is free, at least one pick list is buffered,
and the combined count of active tours, scheduled tours, and staged pallets remains below the dock capacity

---

# Page 9

Bischoff, Meyer, Mohring, Koreis, and Kunze
limit.SchedulingCommitmentPolicycommits only the first job; the remaining jobs stay uncom-
mitted and may be reconsidered when the next trigger occurs. The required state information is prepared by
the respectiveStateAdapterclasses.OBPStateAdaptercollects all open orders and other relevant
information for item assignment and batching, such as the storage location assignment. After a solution
is returned, the orders are removed from the state. TheORSPAdapterprepares relevant information for
routing and scheduling, such as buffered pick lists, layout, and currently active pickers. In the cleanup
step the pick lists that are part of the solution are removed from state. We evaluate sixCoSySolver
configurations for ORSP. Five use a fixed routing heuristic: SShape, Return (RET), Midpoint (MP), Largest
Gap (LG), and Nearest Neighbor (NN). Portfolio selects the pipeline with the lowest current tour makespan
at each ORSP decision. Scheduling within the ORSP pipeline is fixed to earliest due date (EDD).
simulation_engine:
  problems:
    OBP:
      state_adapter: OBPAdapter
      triggers: [WMSRun]
      conditions: []
    ORSP:
      state_adapter: ORSPAdapter
      triggers: [ShiftStart, PickerArrival,
                 PickerIdle]
      conditions: [NPickers(n=1), NPickLists(n=1),
                   DockCapacity()]
(a)SimulationEngineconfiguration
decision_engine:
  problems:
    OBP:
      solver: CoSySolver()
      commitment_policy: CommitAllPolicy
    ORSP:
      solver: CoSySolver()
      commitment_policy:
        SchedulingCommitmentPolicy(n=1) (b)DecisionEngineconfiguration
Figure 3: Simplified CASIM configuration for the grocery retailer case study. Thesimulation_engine
block (a) configures theSimulationEnginewith triggers, conditions, and state adapters; the
decision_engineblock (b) configures theDecisionEnginewith its solver and commitment policy.
5.2 Results
The conducted experiments show four main effects: the configured decision infrastructure is executed as
intended, the system separates into two operational phases, routing performance has limited impact on final
completion time, and the dock-capacity condition acts myopically. We will now discuss this further.
Configured decision infrastructure.The CASIM configuration produces the intended decision
process. The OBP configuration is triggered once by theWMSRunevent and commits the generated batches
to the pick-list buffer. The ORSP configuration is then repeatedly triggered during the shift by the configured
events and solves the online routing and picker scheduling problem whenever the configured conditions
hold. In the Portfolio run, 363 ORSP decisions are made. Table 1 summarizes the selected algorithms by
Portfolio. TheCoSySolverselects mainly between two applicable pipelines:SShape_EDD, selected
in 328 decisions, andNN_EDD, selected in 35 decisions.
Figure 4b shows that the end-to-end time of ORSP decisions decreases over the run. This follows
from the decreasing number of pick lists remaining in the adapted state snapshot. Because the configured
commitment policy commits only the first scheduled job, early decisions consider a larger open buffer,
while later decisions operate on fewer remaining pick lists. For the ORSP decisions, Table 1 further shows
that end-to-end time is dominated by framework overhead rather than the reported algorithm solve time.
This can be explained through Luigi which is used as the pipeline execution tool. It is primarily built for
batch workflows, not for online settings. This confirms that the configured triggers, state adapter, solver,
ranker, and commitment policy interact as expected, while also identifying runtime overhead in the current
prototype implementation.
Two operational phases.Figure 4a summarizes the operational behavior resulting from the six
routing configurations. At the beginning of the shift, pickers are highly utilized and picker productivity

---

# Page 10

Bischoff, Meyer, Mohring, Koreis, and Kunze
0
50
100
Dock
pallets
(a) Operational behavior
500
1000
Avg. tour
makespan [s]
30000 35000 40000 45000 50000 55000
Time [s]
0.00
0.25
0.50
0.75
Avg. picker
utilization
0 100 200 300
Decision index
0
500
1000
1500
2000Decision time [ms]
363 decisions
(b) Portfolio ORSP decisions
SShape_EDD
NN_EDD
SShape RET LG MP NN Portfolio Dock Capacity (98)
Figure 4: Operational behavior and Portfolio decision process. Panel (a) reports dock fill level, average
tour makespan, and picker utilization for the fixed routing heuristics and the Portfolio configuration. Panel
(b) reports end-to-end decision times for ORSP decisions in the Portfolio run, colored by selected pipeline.
Table 1: Pipeline selection and timings for the Portfolio run. Solve denotes the algorithm runtime reported
by the selected pipeline. End-to-end time covers the completeCoSySolvercall, including task execution,
solution loading, and ranking. Overhead is the difference between end-to-end time and reported solve time.
Problem Class Pipeline # Decisions Share Avg. Inputs Solve [ms] End-to-End [ms] Overhead [ms]
OBP FiFo_GreedyIA 1 100.0% 363.0 148.4 188.2 39.8
ORSP SShape_EDD 328 90.4% 171.2 2.9 854.3 851.4
ORSP NN_EDD 35 9.6% 283.6 2.6 1391.1 1388.4
limits throughput. In this phase, shorter routes can increase the rate at which tours are completed. The dock
reaches its configured dock capacity limit of 98 at approximately 33000 s. From this point on, the system
becomes dock-constrained: new tours can only be released when truck departures reduce the dock fill level.
Faster routing therefore creates additional picker idle time rather than increasing system throughput.
Faster routing does not necessarily imply faster completion times.Table 2 shows how the
operational KPIs vary for the different strategies. The routing strategy RET produces the longest average
tour makespan with 1125.3 s, whereas Nearest Neighbour achieves the shortest average tour makespan with
1060.1 s. However, these differences have little effect on final completion time: across all six configurations,
final completion time differs by less than 100 s. This also explains the seemingly counterintuitive behavior of
Return. Although it has the largest average tour makespan, it also has the highest average picker utilization
and the lowest average dock fill. Its longer tours delay pallet arrivals at the dock, keeping pickers busy for
longer and slightly reducing dock congestion.
Portfolio matches the best final completion time, but its system-level advantage is small. Its greedy
selection chooses the pipeline with the lowest current tour makespan at each ORSP decision and therefore
does not account for downstream system effects.
Impact of the dock-capacity condition.Dock trajectories exceed the capacity limit of 98 pallets at
several points due to the myopic character ofDockCapacityCondition. It evaluates the current dock
fill and the number of active or scheduled tours when an ORSP decision is triggered, but does not anticipate

---

# Page 11

Bischoff, Meyer, Mohring, Koreis, and Kunze
Table 2: Comparison of the evaluated routing strategies. Dock fill is reported as the time-weighted mean
and the observed peak; makespan values are given per tour. Best value per column in bold.
Strategy Avg. Util. Final Completion Time [s] Avg. Makespan [s] Avg. Dock Fill Max Dock Fill
SShape 0.47659,101.51,060.6 79.35101
Return0.50459,197.2 1,125.377.13103
Largest Gap 0.482 59,130.6 1,074.7 79.09 102
Midpoint 0.485 59,143.1 1,081.2 77.97 102
Nearest Neighbour 0.476 59,121.41,060.179.37101
Portfolio 0.47659,101.51,060.4 79.37101
the exact future arrival times of all committed tours. Several tours may therefore pass the condition while
the dock is still below capacity and arrive after the threshold has been reached. Enforcing the threshold as a
hard constraint would require modeling dock capacity directly inside the scheduling algorithm or extending
the commitment policy to reject tours whose projected completion would overflow the dock.
6 CONCLUSION
We presented CASIM, a framework for context-aware simulation and decision making in warehouse
operations. CASIM makes the decision infrastructure of picker-to-parts systems configurable by representing
problem classes, triggers, conditions, state adapters, solvers, and commitment policies explicitly within an
event-driven simulation. It further supports context-aware pipeline synthesis, so that applicable algorithm
pipelines can be composed and selected based on the problem class, warehouse context, and configured
objective. CASIM was evaluated on the picking process of a European grocery retailer. The results show
that routing performance is state-dependent: shorter tours help while pickers limit throughput, but mainly
create idle time once the outbound dock is full. Future work should extend CASIM by adapting objectives
during runtime and reducing runtime overhead in pipeline execution.
REFERENCES
Bernhardsson, E., and E. Freider. 2026. “Luigi”. https://github.com/spotify/luigi, accessed 29 th April.
Bessai, J., A. Dudenhefner, B. Düdder, M. Martens, and J. Rehof. 2014. “Combinatory Logic Synthesizer”. InLeveraging
Applications of Formal Methods, Verification and Validation. Technologies for Mastering Change, edited by T. Margaria
and B. Steffen, 26–40. Berlin, Heidelberg: Springer Berlin Heidelberg.
Bischoff, J., A. Meyer, U. Mohring, F. Dunke, M. Barlang, Ö. N. Subaset al. 2026. “Context-Aware Synthesis of Optimization
Pipelines for Warehouse Optimization”.arXiv preprint arXiv: 2606.26852.
Boysen, N., and R. de Koster. 2025. “50 Years of Warehousing Research: An Operations Research Perspective”.European
Journal of Operational Research320(3):449–464.
Chaumet, C., and A. Meyer. 2026. “CoSy-Luigi”. https://github.com/cls-python/cosy-luigi, accessed 29 th April.
Dauod, H., and D. Won. 2022. “Real-Time Order Picking Planning Framework for Warehouses and Distribution Centres”.
International Journal of Production Research60(18):5468–5487.
Gil-Borrás, S., E. G. Pardo, A. Alonso-Ayuso, and A. Duarte. 2020a. “Fixed Versus Variable Time Window Warehousing
Strategies in Real Time”.Progress in Artificial Intelligence9(4):315–324.
Gil-Borrás, S., E. G. Pardo, A. Alonso-Ayuso, and A. Duarte. 2020b. “GRASP with Variable Neighborhood Descent for the
Online Order Batching Problem”.Journal of Global Optimization78(2):295–325.
Henn, S. 2012. “Algorithms for On-Line Order Batching in an Order Picking Warehouse”.Computers & Operations Re-
search39(11):2549–2563.
Henn, S., S. Koch, K. F. Doerner, C. Strauss, and G. Wäscher. 2010. “Metaheuristics for the Order Batching Problem in
Manual Order Picking Systems”.Business Research3(1):82–105.
Heßler, K., and S. Irnich. 2024. “Exact Solution of the Single-Picker Routing Problem with Scattered Storage”.INFORMS
Journal on Computing36(6):1417–1435.
Kallat, F., J. Pfrommer, J. Bessai, J. Rehof, and A. Meyer. 2021. “Automatic Building of a Repository for Component-Based
Synthesis of Warehouse Simulation Models”.Procedia CIRP104:1440–1445.

---

# Page 12

Bischoff, Meyer, Mohring, Koreis, and Kunze
Khan, I., O. Maurer, J. Pätzold, P. Pszona, and J.-D. Salchow. 2024. “Joint Order Selection, Allocation, Batching and Picking
for Large Scale Warehouses”.arXiv preprint arXiv: 2401.04563.
Lorenz, C., A. Otto, and M. Gendreau. 2025. “Picking Operations in Warehouses with Dynamically Arriving Orders: How
Good Is Reoptimization?”.Networks86(2):157–173.
Mäckel, D., J. Winkels, and C. Schumacher. 2021. “Synthesis of Scheduling Heuristics by Composition and Recombination”.
InOptimization and Learning, edited by B. Dorronsoro, L. Amodeo, M. Pavone, and P. Ruiz, 283–293. Cham: Springer
International Publishing.
Mages, A., C. Mieth, J. Hetzler, F. Kallat, J. Rehof, C. Riestet al. 2022. “Automatic Component-Based Synthesis of
User-Configured Manufacturing Simulation Models”. In2022 Winter Simulation Conference (WSC), 1841–1852 https:
//doi.org/10.1109/WSC57314.2022.10015425.
Merschformann, M., L. Xie, and H. Li. 2018. “RAWSim-O: A Simulation Framework for Robotic Mobile Fulfillment Systems”.
Logistics Research11(8):1–11.
Meyer, A., H. Kutabi, J. Bessai, and D. Scholtyssek. 2025. “CLS-Luigi: Analytics Pipeline Synthesis”. InLearning and
Intelligent Optimization, edited by P. Festa, D. Ferone, T. Pastore, and O. Pisacane, 269–284. Cham: Springer Nature
Switzerland.
Muter, I., and T. Öncan. 2015. “An Exact Solution Approach for the Order Batching Problem”.IIE Transactions47(7):728–738.
Pardo, E. G., S. Gil-Borrás, A. Alonso-Ayuso, and A. Duarte. 2024. “Order Batching Problems: Taxonomy and Literature
Review”.European Journal of Operational Research313(1):1–24.
Pfrommer, J., A. Rinciog, S. Zahid, M. Morrissey, and A. Meyer. 2022. “SLAPStack: A Simulation Framework and a Large-Scale
Benchmark Use Case for Autonomous Block Stacking Warehouses”. InComputational Logistics, edited by J. de Armas,
H. Ramalhinho, and S. V oß, 291–305. Cham: Springer International Publishing.
Pinto, A. R. F., M. S. Nagano, and E. Boz. 2023. “A Classification Approach to Order Picking Systems and Policies: Integrating
Automation and Optimization for Future Research”.Results in Control and Optimization12:100281.
Rinciog, A., and A. Meyer. 2021. “Fabricatio-RL: A Reinforcement Learning Simulation Framework for Production Scheduling”.
In2021 Winter Simulation Conference (WSC), 1–12 https://doi.org/10.1109/WSC52266.2021.9715366.
van Gils, T., A. Caris, K. Ramaekers, and K. Braekers. 2019. “Formulating and Solving the Integrated Batching, Routing, and Picker
Scheduling Problem in a Real-Life Spare Parts Warehouse”.European Journal of Operational Research277(3):814–830.
Weidinger, F., N. Boysen, and M. Schneider. 2019. “Picker Routing in the Mixed-Shelves Warehouses of E-Commerce Retailers”.
European Journal of Operational Research274(2):501–515.
Winkels, J., F. Özkul, R. Sutherland, J. Löhn, S. Wenzel, and J. Rehof. 2024. “Component-Based Synthesis of Structural
Variants of Simulation Models for Changeable Material Flow Systems”. In2024 Winter Simulation Conference (WSC),
1657–1668 https://doi.org/10.1109/WSC63780.2024.10838927.
AUTHOR BIOGRAPHIES
JANIK BISCHOFFis a Researcher and PhD candidate at the Institute for Information Management in Engineering (IMI),
Karlsruhe Institute of Technology (KIT), Germany. He develops data-driven decision support for logistics, combining optimization
with automated algorithm selection and discrete event simulation. His e-mail address is janik.bischoff@kit.edu.
ANNE MEYERis a Professor of Data Science in Mechanical Engineering at the Institute for Information Management in
Engineering (IMI), Karlsruhe Institute of Technology (KIT), Germany. Her research focuses on developing adaptive IT systems
for planning and control in Production and Logistics through the combination of optimization and machine learning, with em-
phasis on selecting and combining methods based on task, objective, and available data. Her e-mail address is anne.meyer@kit.edu.
UTA MOHRINGis an Assistant Professor at the University of Zurich. Her research develops prescriptive models for on-demand
transportation, shared mobility, and logistics, with a focus on stochastic systems with strategic agents. Her e-mail address is
uta.mohring@business.uzh.ch.
JONAS KOREISis a Researcher in Logistics and Operations Management affiliated with Technical University of Darmstadt
with a focus on warehouse operations and distribution logistics. His work examines operational processes and system behavior
in both manual and technology-supported environments. His e-mail address is koreis@pscm.tu-darmstadt.de.
LENNART KUNZEis a Researcher in Logistics and Operations Management at Technical University of Darmstadt focusing
on warehouse and distribution systems, with particular emphasis on human–automation interaction in logistics operations. His
e-mail address is kunze@pscm.tu-darmstadt.de.
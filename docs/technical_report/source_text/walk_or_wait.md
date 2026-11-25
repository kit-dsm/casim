# Page 1

Walking vs. Waiting: Performance Impact of Waiting Strategies in Manual
Warehouses
Maximilian Barlanga, Timo Lehmanna, Kai Furmansa
aKarlsruhe Institute for Technology, Kaiserstraße 12, Karlsruhe, 76131, Baden-W¨ urttemberg, Germany
Abstract
Manual picker-to-parts warehouses often operate under low to moderate utilisation, where the decision of when to
start a picking tour can influence both operational efficiency and order responsiveness. While the online order picking
literature has largely focused on batching and routing under the assumption of a permanent order backlog, the opera-
tional value of deliberately adjusting the start of a tour to collect additional orders remains insu fficiently understood.
This study contributes to the online order picking literature by quantifying the operational impact of waiting strategies
under realistic, dynamic demand conditions. To this end, we develop a modular discrete-event simulation model that
integrates batching, multiple routing heuristics and a family of waiting strategies with interventionist updates during
an ongoing tour. The model captures key warehouse design and control parameters such including layout geometry,
batch capacity, order size probability distributions, storage policy, number of pickers, arrival patterns and due dates.
Performance is evaluated using the key performance indicators (KPIs) mean order completion time (MOCT), mean
length per item (MLPI), and tardiness (TARD). The results reveal a clear trade-o ffbetween responsiveness and effi-
ciency. Waiting for full batches minimises travel distance but often increases MOCT and TARD, whereas moderate
waiting rules combined with Nearest Neighbour routing substantially reduce MOCT and TARD at only modest dis-
tance penalties. These benefits are particularly pronounced in small to medium-sized warehouses and under low to
medium load.
Keywords: Warehouse Operations, Waiting Strategies, Latin Hypercube Sampling, Discrete-event simulation
1. Introduction
Many manual picker-to-parts warehouses exhibit
highly variable order arrival patterns. As a result, their
average utilization over time remains below the installed
capacity, and short phases of low demand frequently oc-
cur. However, even in underutilized periods, order dead-
lines still mandate timely fulfilment. As a consequence,
pickers may be idle and once new orders arrive, they
may already be close to or beyond their due dates. This
mismatch between available capacity and time-critical
orders creates an operational problem that is not well
handled by conventional order-picking models.
In typical scientific treatments of order picking, it is
assumed that a su fficient backlog of orders is always
present. Under this assumption, batching and rout-
ing decisions can be optimised over a stable pool of
waiting orders, and picker idleness is negligible. In
practice, however, especially in warehouses with low
to moderate load, new orders arrive sporadically, and
the system frequently faces situations in which pickers
are idle while waiting for new orders to enter the sys-
tem. The order picking problem, defined as the fulfil-
ment of customer orders from available warehouse in-
ventory, is therefore particularly challenging in dynamic
environments where orders arrive over time and are not
known in advance. This setting is commonly referred
to as the online order picking problem. In the online
setting, the warehouse management system must make
operational decisions based on incomplete information
about future order arrivals. Order batching, routing, as-
signment and selection decisions are thus necessarily
myopic and can lead to suboptimal performance, even
though they remain feasible and implementable in real-
world e-commerce applications. Waiting strategies de-
liberately control the start time of the next picking tour
in this myopic decision environment: instead of initiat-
ing a tour as soon as a predefined number of orders is
available, the system may advance its start, thereby ac-
cepting incomplete information about future orders in
order to influence batching quality and resource utiliza-
tion. This introduces a fundamental trade-o ff. On the
Preprint submitted to Elsevier September 23, 2026

---

# Page 2

one hand, waiting allows the system to collect more in-
formation and to form batches that are more e fficient
from a travel perspective. On the other hand, waiting
delays the start of order fulfilment and may increase or-
der completion times and tardiness.
Despite its practical relevance, the waiting strategy
problem has received limited attention in the literature.
Comprehensive reviews of manual warehouse opera-
tions and online order picking, such as De Koster et al.
(2007), Gu et al. (2007), and Casella et al. (2023), pro-
vide extensive coverage of design, batching, and routing
problems but do not explicitly treat waiting as a sep-
arate decision problem. More recent work has begun
to recognise waiting as a distinct aspect of online order
picking. Pardo et al. (2024) explicitly include waiting
strategies as a sub-problem in their taxonomic frame-
work, identifying this as an emerging research domain.
Gil-Borr´as et al. (2024) provide the most relevant foun-
dational contribution by formulating the waiting prob-
lem mathematically and evaluating several rule-based
waiting strategies in a simulation setting. Their work es-
tablishes a theoretical basis for determining start times
of batches under online conditions.
However, several important limitations remain. First,
most existing studies either assume high order volumes
or focus on sophisticated batching algorithms, implic-
itly presupposing that a substantial backlog of orders is
available for optimisation. Under low-load conditions,
this assumption no longer holds and the relative im-
portance of waiting strategies may change fundamen-
tally. Second, the interaction between waiting strate-
gies and other operational decisions, such as routing
heuristics, storage policies, layout design, arrival pro-
cesses, and due-date structures, has not been analysed
systematically. Existing simulation studies typically use
static instance sets with limited variation in these pa-
rameters, which restricts the generalisability of their in-
sights. Third, the conditions under which waiting can
improve mean order completion times in underutilised
warehouses, rather than simply trading distance against
delay, remain insufficiently understood.
This study addresses these gaps by investigating the
effectiveness of waiting strategies in manual picker-to-
parts warehouses operating under low to moderate util-
isation. The central research question is:
Under which operational conditions can wait-
ing strategies be applied in manual ware-
houses to improve mean order completion
times to achieve a favourable trade-o ffbe-
tween improved mean order completion times
and effective resource utilisation?
The aim of this study is to evaluate the impact of
waiting strategies in combination with practice-oriented
routing heuristics on punctuality, speed and e fficiency,
as captured by suitable key performance indicators. The
insights gained enable a quantitative assessment of the
trade-offbetween resource utilization and the timely
completion of orders. A thorough understanding of
how waiting strategies interact with practically relevant
batching and routing policies allows these strategies to
be applied in an adaptive manner, so that the most criti-
cal warehouse objective at a given point in time can be
systematically prioritized.
To answer this question, we develop a modular
discrete-event simulation model of a manual picker-to-
parts warehouse. The model assumes first-come-first-
served (FCFS) batching and allows for different routing
heuristics, waiting strategies, and interventionist mech-
anisms. In particular, we analyse the following waiting
strategies when a picker becomes idle at the depot:
• Full-batch waiting: the picker waits until a batch is
completely filled (up to its capacity) and then starts
the next tour.
• Partial-batch waiting: the picker waits until a spec-
ified number (or fraction) of orders for the next
batch is available and then starts the tour.
• Immediate dispatch: the picker immediately starts
a new tour even if no order is yet available; new
orders are then assigned to the ongoing tour via an
interventionist mechanism.
The simulation framework is designed to represent
a wide range of warehouse configurations and operat-
ing conditions. It incorporates di fferent routing strate-
gies (Nearest Neighbour, S-Shape, Largest Gap, Re-
turn), storage policies (e.g., random uniform and ABC-
based assignments), order size probability distributions,
layout geometries, numbers of pickers, and order arrival
processes. Order arrivals can follow a Poisson distribu-
tion or wave-like patterns. Due dates are modelled in
several ways, including fixed shift-end due dates, con-
stant o ffsets after order arrival, and mixtures of both.
The model also supports interventionist strategies, in
which batches and routes can be updated while a tour
is already in progress.
Our contribution is twofold. First, we extend the
emerging literature on waiting strategies in online order
picking by providing a comprehensive empirical evalu-
ation of their performance under systematically varied,
practically relevant conditions, including di fferent lev-
els of system utilization aimed at sustaining high pro-
ductivity even under high load. In addition to strategies
2

---

# Page 3

previously discussed in the literature, we introduce and
analyse an “immediate dispatch” strategy that is only ef-
fective in combination with interventionist updates and
that represents an extreme case of minimising idle time
at the cost of highly uncertain future batch composi-
tion. Second, we combine a detailed one-factor-at-a-
time experimental design with a Latin Hypercube Sam-
pling (LHS) approach to study both isolated factor ef-
fects and multi-factor interactions. This enables us to
quantify the trade-offbetween responsiveness (mean or-
der completion time) and efficiency (travel distance per
item), to identify regimes in which waiting strategies
are beneficial, and to assess the robustness and general-
isability of our findings across a broad parameter space.
The remainder of this paper is organised as follows.
Section 2 reviews the relevant literature on online order
picking, batching, routing, and waiting strategies. Sec-
tion 3 introduces the simulation model and describes the
implemented operating strategies. Section 4 presents
the experimental design, including literature-based in-
stances, one-factor-at-a-time experiments, and the Latin
Hypercube Sampling framework. Section 5 reports the
numerical results, Section 6 discusses the findings, and
Section 7 derives managerial implications. Section 8
concludes the paper and outlines avenues for future re-
search.
2. Literature review
Order batching and routing decisions in manual
picker-to-parts systems have been extensively studied,
particularly with respect to the trade-o ffbetween oper-
ational efficiency and customer order throughput time.
This section reviews these contributions on (i) analyti-
cal models in relation to waiting strategies, (ii) online
order batching and waiting strategies under dynamic or-
der arrivals, and (iii) interventionist and re-optimisation
approaches. We then identify the remaining research
gaps addressed in this study.
2.1. Analytical models for batching and throughput
time
Chew and Tang (1999) present an analytical model
for manual picking systems that provides the exact
probability mass function and the first two moments of
picking tour lengths under an S-shape routing heuris-
tic. By embedding this travel-time model into a queu-
ing framework, they derive order throughput times and
identify optimal batch sizes. Their work highlights the
intrinsic trade-offbetween batching more orders to in-
crease picking efficiency and the additional waiting time
incurred before tour release.
Van Nieuwenhuyse and de Koster (2009) explicitly
define the minimisation of customer order throughput
time as a key performance indicator in warehouse oper-
ations. Using an analytical model with both fixed and
variable time windows, they study the impact of batch-
ing policies, capacity levels, and picking and sorting
operations on average throughput times. They show
that the number of orders per batch drives two op-
posing effects: small batches underutilise capacity and
suffer from high fixed set-up costs per batch, whereas
large batches increase waiting times and hence overall
throughput times. This yields an interior optimum for
both batch size and time window length. Importantly,
they find that allowing tours to start before the maxi-
mum batch size is reached (variable time window) can
substantially reduce throughput time.
Xu et al. (2014) extend the analytical modelling of
order throughput time under variable time windows by
considering a two-level storage system with di fferent
processing speeds. Their results confirm a convex re-
lationship between the expected total order throughput
time and the batch size, and they analyse how ware-
house layout parameters a ffect the optimal batch size.
In particular, fewer and shorter aisles lead to shorter or-
der throughput times, which aligns with intuition. Their
analysis is based on S-shape routing and a random stor-
age policy.
Bukchin et al. (2012) adopt a Markov decision pro-
cess (MDP) framework to derive optimal order release
policies. They focus on the timing of batch initiation,
approximating routing costs via an auxiliary function.
From the MDP model, they derive a heuristic policy,
which is, however, only computationally feasible for
very small instances and thus of limited practical rele-
vance. A key insight is that the optimal policy is largely
governed by a slack parameter, defined as the di ffer-
ence between the promised delivery time and the pick-
ing time, which quantifies how much time can be ex-
ploited for waiting. Moreover, they observe a distinc-
tion between steady-state and transient periods. In the
steady state, time-independent release policies are opti-
mal, whereas in the transient state, time-dependent pat-
terns emerge, likely driven by approaching order dead-
lines.
Mohring et al. (2024) develop a discrete-time Markov
chain model to study cuto ff-based shipment promises
in deadline-oriented order fulfilment processes. Cus-
tomers ordering before a time-dependent cut-offreceive
same-cycle shipment, while orders placed after the cut-
offare assigned to the next cycle; the stochastic time
between cut-offand deadline is used for order process-
ing, subject to uncertain demand and processing capac-
3

---

# Page 4

ity. Their numerical analysis shows that achievable ser-
vice levels are strongly driven by system utilisation and
demand/capacity variability: early cut-offs substantially
improve service levels but at the expense of longer order
response times, whereas late cut-o ffs support short re-
sponse times but lead to lower service levels, especially
under high utilisation.
2.2. Online order batching and waiting strategies
Henn (2012) investigates online order batching under
uncertainty, comparing several batching heuristics in a
dynamic setting. He employs both fixed and variable
time window batching (FTWB and VTWB) to control
batch formation. In this context, postponement strate-
gies are used. Even when enough orders are avail-
able to form several batches, batching is delayed to al-
low additional incoming orders to potentially improve
batch quality. His results indicate that such postpone-
ment does not justify the additional waiting time and
that sophisticated batching policies are more important
than sophisticated waiting policies. However, this con-
clusion only holds if there are su fficient orders to form
multiple batches; otherwise, the potential for optimisa-
tion cannot be exploited.
Zhang et al. (2017) address online order batching and
sequencing for multiple pickers in manual warehouses
and argue that conventional FTWB and VTWB rules
are insufficient in highly dynamic e-commerce environ-
ments characterized by small order sizes, high arrival
frequencies, and stochastic arrival times. They pro-
pose a hybrid rule-based algorithm that distinguishes
off-peak, normal, and peak periods based on the ob-
served arrival rate in a fixed time window. Orders are
processed immediately without batching in off-peak pe-
riods, batched in normal periods, and split into multiple
batches using a batching heuristic in peak periods. They
also compare two allocation rules, assigning batches ei-
ther to idle or busy pickers. Their study is limited to
S-Shape routing and random storage.
Gil-Borr´as et al. (2020) analyse waiting strategies at
the depot using rule-based FTWB (parameterised by
waiting time in minutes) and VTWB (parameterised
by the number of waiting orders). They consider two
batching strategies—first-come-first-served (FCFS) and
a greedy strategy based on order weight—and two ob-
jective functions: pure picking time and completion
time, defined as picking time plus waiting time. They
find that a no-wait strategy performs best when min-
imising completion time, whereas a VTWB strategy
with 16 orders performs best in terms of picking time.
Their study is limited by the exclusive use of an S-Shape
routing heuristic and a small set of 16 test instances.
Moreover, the objective functions are interdependent,
since picking time is part of completion time. Never-
theless, they provide empirical evidence that the choice
of waiting strategy materially affects completion times.
D’Haen et al. (2024) also analyse the trade-o ffbe-
tween throughput time and efficiency in the presence of
dynamic order arrivals. They introduce an algorithm
that temporarily postpones incomplete batches while
prioritising complete ones, as long as no order in the in-
complete batch is due within the next 20 minutes. Their
experiments compare three batching strategies (earliest
due date batching, seed batching, and a large neighbour-
hood search metaheuristic) and two routing strategies
(S-Shape and a LKH heuristic) under this waiting pol-
icy. The authors show that appropriately designed wait-
ing strategies can substantially reduce tardiness, and
that batching and waiting strategies are strongly inter-
dependent.
Gil-Borr´as et al. (2024), which is the most directly
related work to the present study, define the online or-
der batching problem with time windows as a mathe-
matical model and evaluate several fixed and variable
waiting strategies in a simulation study. They combine
three batching and four routing strategies and consider
picking time, completion time and maximum through-
put time as performance measures. They conclude that
the relative performance of waiting strategies is largely
independent of the routing policy. However, their set-
ting does not allow for interventionist strategies, i.e.
batches cannot be modified once the tour has started. In
addition, the employed datasets are relatively small with
few replications and limited parameter variation, which
restricts insights into which warehouse characteristics
and demand patterns make waiting strategies beneficial.
2.3. Interventionist routing and re-optimisation
Lu et al. (2016) recognise the importance of short
order completion times and propose an intervention-
ist strategy that dynamically adjusts an already started
picking route when new information becomes avail-
able. In their baseline scenario, tours are initiated only
when batches are full and routed using the exact algo-
rithm of (Ratli ffand Rosenthal, 1983) for rectangular
warehouses. In the interventionist scenario, tours are
launched once batches are 25% full, and subsequently
filled up along the route if new orders arrive. The rout-
ing algorithm is extended accordingly. A second experi-
ment compares this interventionist, DP-based approach
with a Largest Gap heuristic, demonstrating the supe-
riority of exact routing over heuristic methods in their
setting.
4

---

# Page 5

Giannikas et al. (2017) build on Lu et al. (2016) and
investigate three interventionist strategies: an accept-all
strategy, in which all orders arriving after route start are
accepted until capacity is reached; an order-completion-
time strategy, which only accepts new orders if the av-
erage order completion time remains below a threshold;
and an interventionist re-batching strategy, in which all
orders are re-batched when new orders arrive. In all
strategies, tours are initiated once N orders have accu-
mulated. Their results show that N = 1 (i.e., waiting
for a single order before starting) yields the best perfor-
mance in most cases. Performance deteriorates at very
low arrival rates, where intervention opportunities are
scarce, and at very high arrival rates, where capacity
is almost always fully utilised, leaving no room for in-
tervention. Among the strategies, accept-all performs
worst, while strategies that explicitly minimise order
completion time achieve significant improvements.
Lorenz et al. (2024) analyse the potential of waiting
using an omniscient algorithm (complete-information
optimal solutions) to estimate the upper bound of im-
provement achievable through strategic waiting. They
compare strategic waiting for more information, vari-
able time windows (VTWB), and interventionist strate-
gies. The problem is characterised as an “all-in gam-
ble”: delay always incurs a certain immediate loss,
while the benefit from better information is uncer-
tain. Their results suggest that interventionist strate-
gies are generally preferable and should be combined
with strategic waiting. They also point to strategic re-
location where pickers are moving towards areas where
new orders are likely to appear as an additional lever to
reduce throughput times. A refined dynamic program-
ming extension of Ratliffand Rosenthal’s routing algo-
rithm is used to gain theoretical insights, but it is not
directly applicable in operational settings, because the
algorithm cannot anticipate the uncertainty of incoming
orders compared to the omniscient algorithm.
Lorenz et al. (2025) focus on the potential of re-
optimisation in response to new order arrivals. Rather
than anticipating future orders, their approach re-
optimises routing decisions as soon as new information
is available. Explicit waiting strategies are not consid-
ered, and the authors argue against deliberate waiting
due to its uncertain benefits, referring also to (Henn,
2012), who reached similar conclusions when su ffi-
cient orders are available to form full batches. As in
their earlier work, omniscient algorithms are used as
benchmarks and exact routing algorithms are employed
to quantify the theoretical potential of re-optimisation,
even though these methods are not directly imple-
mentable in practice.
2.4. Synthesis, research gap and contribution
Across these studies, several robust patterns emerge.
First, there is strong analytical and empirical evidence
for a convex relationship between batch size and or-
der throughput time (Van Nieuwenhuyse and de Koster,
2009; Xu et al., 2014), reflecting the fundamental
trade-offbetween batching-induced efficiency gains and
waiting-induced delays. Second, waiting strategies
based on fixed or variable time windows can improve
performance under certain conditions, but their benefits
are highly context-dependent and interact with batching
and routing policies (Henn, 2012; Zhang et al., 2017;
Gil-Borr´as et al., 2020; D’Haen et al., 2024; Gil-Borr´as
et al., 2024). Third, interventionist and re-optimisation
strategies show substantial potential to reduce comple-
tion times by exploiting new information during tour ex-
ecution (Lu et al., 2016; Giannikas et al., 2017; Lorenz
et al., 2024, 2025), but most existing work do not scale
to realistic problem sizes or on highly stylised settings.
Despite this progress, several gaps remain:
• Limited integration of waiting and interven-
tionist strategies: Recent simulation studies on
waiting strategies typically do not allow for inter-
ventionist batch modification during ongoing tours
(Gil-Borr´as et al., 2020, 2024).
• Restricted scalability and scope of existing
datasets: Existing studies rely on small or stylised
datasets with limited variation in key parameters,
which restricts the generalisability of their find-
ings on the effectiveness of waiting strategies (Gil-
Borr´as et al., 2020, 2024).
• Insufficient analysis of interactions: Prior work
focuses predominantly on actual routing decisions,
without systematically analysing the interaction
between waiting and warehouse layout character-
istics (Lu et al., 2016; Lorenz et al., 2024).
• Lack of insight into the operational trade-o ff:
There is limited systematic evidence on how ware-
house design parameters (e.g., number and length
of aisles, storage assignment policy) and order
arrival characteristics (e.g., time-varying arrival
rates, utilisation levels) a ffect the performance of
waiting and interventionist strategies.
As a consequence, there is a lack of structured, quan-
titative insights into the operational conditions under
which waiting strategies provide a favourable trade-o ff
between shorter order completion times and effective re-
source utilisation.
5

---

# Page 6

The present study addresses these gaps by (i) using
scalable routing heuristics that are implemented in prac-
tice, (ii) systematically combining waiting and routing
strategies with interventionist batch modification, and
(iii) evaluating their performance across a broad range
of warehouse parameters.
3. Simulation model
This section describes the discrete-event simulation
model used in all experiments. The model represents a
manual picker-to-parts warehouse in which one or more
workers repeatedly depart from and return to a central
depot to collect items for customer orders. The system
dynamics arise from the interaction of several interde-
pendent operational decisions: batch creation, batch se-
lection and assignment, waiting policies at the depot,
routing within the warehouse, and optional interven-
tionist updates during a tour.
Although analytical models can approximate aggre-
gate performance, they typically rely on restrictive dis-
tributional assumptions and simplified boundary con-
ditions, which limit the extent to which a broad range
of parameter settings and strategy combinations can be
evaluated consistently. This makes it di fficult to use
purely analytical approaches to answer our research
question with the required level of precision. We there-
fore develop a discrete-event simulation model that ex-
plicitly represents the control logic of batching, wait-
ing and routing decisions and, being less constrained by
such assumptions, allows flexible and fine-grained vari-
ation of warehouse and demand parameters, as well as
systematic comparison of heuristic strategies under re-
alistic operating conditions.
For each simulation run, a set of system parameters
and operating strategies is specified, and the model then
executes a sequence of decisions for every tour. When-
ever a picker becomes available at the depot, the follow-
ing decision steps are executed: (i) batch creation, (ii)
assignment and selection, (iii) application of a waiting
strategy, and (iv) tour routing (including possible inter-
ventionist updates).
A schematic flow chart of the simulation is provided
in the online appendix.
3.1. Assumptions and system configuration
The simulation model captures the following system
characteristics and assumptions:
Warehouse and resources. We consider a rectangular
warehouse with parallel storage aisles connected by
cross aisles. A central depot is located at the bottom left
corner and serves as the start and end point of all tours.
One or more identical pickers operate in the system.
Pickers move at a constant walking speed of one length
unit per time unit. Congestion and blocking e ffects in
aisles are neglected; pickers do not interact physically
and can occupy the same aisle segment without delay.
Order arrival and processing. Customer orders arrive
dynamically over time according to a specified stochas-
tic arrival process. Each order consists of a number of
order lines sampled from a discrete distribution. Pick
time per item is assumed constant and set to one time
unit, so that travel time dominates the picker workload.
Handling times at the depot are neglected, implying that
a picker can start a new tour with a new trolley immedi-
ately after returning.
Capacity and batching. Capacity is defined as the max-
imum number of concurrent orders in a batch. This re-
flects trolley-based constraints (number of bins per trol-
ley) and is more representative of picker-to-parts oper-
ations than weight-based limits. Within a batch, all or-
ders are picked in a single tour.
Due dates and performance evaluation. Each order is
assigned a due date when it arrives. Due dates do not in-
fluence operational decisions in the model but are used
for performance evaluation via tardiness. The simula-
tion is run over a finite planning horizon that represents
a shift. The system starts from an operational ready
state with fully stocked storage, all pickers located at
the depot, and no initial order backlog. Because we
analyse finite-horizon shift operations starting from this
ready state, no warm-up period is discarded; perfor-
mance metrics are aggregated over the full horizon until
no further events remain in the event queue.
3.2. Decision logic and operating strategies
The control logic comprises five main components,
which are invoked whenever a picker is idle at the depot.
Batch creation. Batch creation determines how cus-
tomer orders are assigned to picking batches. We em-
ploy a first-come-first-served (FCFS) policy. Orders are
considered in order of arrival and added to the current
open batch until its capacity n is reached. The batch
capacity n denotes the maximum number of orders per
batch and is treated as factor in the design of experi-
ments. Once a batch is full, subsequent orders are as-
signed to the next batch.
6

---

# Page 7

Batch selection and assignment. Batch selection deter-
mines when a batch is released for picking, whereas as-
signment refers to the allocation of a released batch to
a picker. A FCFS rule is used for batch selection, i.e.
batches are dispatched in the order in which they be-
come available. Assignment is performed by a greedy
heuristic that always allocates the next available batch
to the next available picker. The selection and assign-
ment logic is deliberately kept simple and deterministic
to isolate the e ffects of waiting and routing strategies
rather than analysing workload balancing across pick-
ers.
Waiting strategies. Waiting strategies control how long
the system defers the start of a new tour once the picker
is idle at the depot. For a given batch capacity n,, we
consider n + 1 different strategies for a given batch ca-
pacity n. A wait-k strategy, with k ∈ { 0, 1, . . . ,n}, initi-
ates a tour as soon as at least k orders have accumulated
in the next batch. Hence, k = 0 corresponds to imme-
diate dispatch upon picker availability, whereas k = n
corresponds to waiting until the batch is full.
Routing strategies. Once a batch is dispatched, a rout-
ing strategy is applied to generate the picking tour
through the warehouse. We implement four commonly
used routing heuristics: S-Shape, Largest Gap, Return,
and Nearest Neighbour (see De Koster et al. (2007) for
detailed descriptions). An exact dynamic programming
(DP) routing algorithm following Ratliffand Rosenthal
(Ratliffand Rosenthal, 1983) was also implemented and
used in preliminary experiments, but is excluded from
the main experimental analysis due to scalability and
practicality considerations.
An exception is required for the extreme wait-0 strat-
egy in combination with an initially empty batch. If a
tour were started with zero orders, the picker would im-
mediately return to the depot without visiting any aisle.
To avoid such degenerate behaviour, we assign an initial
“dummy” route that visits all aisle entrances according
to the chosen routing strategy and assumes a hypothet-
ical pick at each rack. This ensures that the picker fol-
lows a physically meaningful path and allows interven-
tionist strategies to add new orders along this route. This
case is included in the analysis as the opposite extreme
to waiting for full batches.
Interventionist updates. The model supports interven-
tionist strategies, i.e., dynamic modification of an ongo-
ing tour in response to newly arriving orders. Incoming
orders may be assigned to the currently active batch as
long as its capacity is not yet reached. Whenever a new
order is added to the current batch, the remaining part of
the tour is re-optimised according to the chosen routing
heuristic. Only orders that can be fully served on the
remaining route are accepted. For the wait-0 strategy,
interventionist updates are mandatory.
3.3. Warehouse and demand model
The warehouse and demand environment is parame-
terised as follows. These factors define the class of sys-
tems that can be represented by the simulation model;
specific factor levels used in the experiments are de-
tailed in Section 4.
• Layout. Rectangular layout with a specified num-
ber of aisles, rack length (locations per aisle) and
aisle width resulting in the overall warehouse di-
mensions.
• Order characteristics. Number of order lines per
order, sampled from a discrete distribution.
• Order arrival process. Orders arrive according to
a specified stochastic process. The process param-
eters determine the e ffective arrival rate and tem-
poral variability.
• Due dates. Each order is associated with a due
date, specified either as a fixed point in time (e.g.,
end of shift) or as an o ffset from the order arrival
time.
• Article distribution. Spatial distribution of SKUs
across storage locations.
• Storage policy Assignment of SKUs to locations
according to a specified storage policy.
3.4. Performance Measures
We focus on performance indicators that capture the
trade-offbetween responsiveness and resource utilisa-
tion in warehouse operations:
• Mean order completion time (MOCT). Average
time from order arrival to completion of picking.
This measure reflects system responsiveness.
• Mean length per item (MLPI). Total distance
walked by all pickers divided by the total num-
ber of picked items. This measure approximates
travel-effort-related resource utilisation and pick-
ing efficiency.
7

---

# Page 8

• Tardiness (TARD). Average positive deviation of
completion time from the due date across all or-
ders, i.e.,
TARD = 1
N
NX
i=1
max{0, Ci − Di},
where Ci and Di denote completion time and due
date of order i, respectively. Tardiness captures the
extent to which due-date requirements are violated.
These metrics jointly allow us to quantify the trade-
offbetween mean order completion time and resource
utilisation induced by different combinations of waiting,
routing and interventionist strategies.
3.5. Implementation, replication and validation
The model is implemented as a discrete-event simu-
lation in Python. For each combination of factor levels
(i.e., each experimental configuration), we perform 100
independent replications using di fferent random seeds.
This choice is justified by a preliminary variance assess-
ment, which showed that, for the KPIs considered, the
resulting 95% confidence intervals for the mean corre-
spond to a relative half-width of approximately 5% or
less. Since a 5% relative precision level is deemed suffi-
cient for the purposes of this study, increasing the num-
ber of replications would only marginally reduce statis-
tical uncertainty at disproportionate computational cost.
Consequently, we fix the number of simulation runs per
scenario at 100.
For each configuration and factor level combination,
we compute the sample mean, standard deviation and
95% confidence interval of MOCT, MLPI and TARD
across the replications. To evaluate whether differences
are statistically significant, we compare the correspond-
ing confidence intervals and classify e ffects as signifi-
cant when the intervals do not overlap.
To assess the validity of the simulation model, we
benchmark it against results reported in the literature.
Specifically, 24 benchmark instances from the Albareda
test set are reproduced, which are also used in Gil-
Borr´as et al. (2024) and were originally published in
Albareda-Sambola et al. (2009). For each instance, the
result is compared to the corresponding reference value,
and the mean absolute percentage error (MAPE) over all
instances is computed. The resulting MAPE of 2.3% in-
dicates a close agreement between the simulation output
and the published results, so that the implementation is
considered sufficiently accurate for the purposes of this
study.
4. Design of experiments
This section describes the experimental design used
to evaluate combinations of waiting and routing strate-
gies under varying operational conditions. We em-
ploy three complementary experiment types: (i) replica-
tions of established literature-based instances; (ii) a one-
factor-at-a-time (OFAT) design to isolate single-factor
effects; and (iii) a Latin Hypercube Sampling (LHS) de-
sign to study multi-factor interactions. Literature-based
instances replicate a four-hour shift to ensure compa-
rability with prior work, whereas OFAT and LHS ex-
periments adopt an eight-hour horizon to reflect typical
warehouse operations.
The instances used in this study are provided as a
publicly available instance set at [Anonymised]
Together, these experiments allow us to address our
main research question under which operational condi-
tions can deliberate waiting strategies improve mean or-
der completion times, and how robust are these e ffects
when multiple system parameters vary simultaneously.
4.1. Selection and generation of experimental data
The choice of experimental data affects validity, com-
parability and practical relevance. Three principal data
types are commonly employed in computational exper-
iments: real-world data, literature-based instances and
synthetic data.
Real-world data provide the highest practical rele-
vance but are typically available only for a specific op-
erational context and therefore reflect a single, specific
use case configuration. Moreover, such data are often
scarce, incomplete and subject to confidentiality con-
straints. Since our methodology requires systematic
factor level variation and design-of-experiments tech-
niques, relying on real-world data from a single system
would not be suitable.
Literature-based instances are peer-reviewed bench-
marks widely used for comparability across studies.
They provide recognised test cases and scientific credi-
bility, but are static by design. Factors cannot be mod-
ified without departing from the benchmark, and their
scope may be limited or not fully representative of con-
temporary operational practices.
Synthetic data are generated under controlled pro-
cesses, maximising flexibility for factor configuration
and enabling sensitivity analyses and scalability studies.
They avoid confidentiality issues, allow exact replica-
tion and support rigorous statistical analysis. Their re-
alism depends on the quality of the generation process,
which can be designed to emulate practical structures
while maintaining experimental control.
8

---

# Page 9

Table 1: Qualitative assessment of experimental data types
Real data Literature in-
stances
Synthetic data
Relevance +++ ++ + to ++
Comparability + +++ ++
Factor level varia-
tion
+ + +++
Data availability + ++ +++
Support for DoE + ++ +++
Relevance vs. Comparability
Validity vs. Adaptability
Realism vs. Control
Real Literature
Synthetic
Figure 1: Conceptual trade-offs between data types
Table 1 summarises this three-way comparison be-
tween real, literature-based and synthetic data along key
criteria, while Figure 1 provides a conceptual view of
the associated trade-offs.
In this study, we adopt a hybrid approach that
leverages complementary strengths: literature-based in-
stances provide scientific grounding and comparability,
while synthetic instances enable controlled parameter
variation, sensitivity analysis and statistical robustness.
4.2. Literature-based instances
We reproduce two instance sets commonly used in
the online order batching literature, originally proposed
by Albareda-Sambola et al. (2009) and Henn (2012).
These instance families were also used by Gil-Borr ´as
et al. (2020) and Gil-Borr ´as et al. (2024). The data sets
are publicly available athttps://grafo.etsii.urjc
.es/optsicom/oobp . Both sets consider two storage
assignment policies (Random and ABC).
Albareda instances
• Four warehouse layouts with distinct geometries
• Order size distributions (order lines per or-
der): U{1, . . . ,7}, U{2, . . . ,10}, U{5, . . . ,25} and
U{1, . . . ,36}
• Four order arrival volumes: 100, 150, 200 and 250
orders per shift
• Two storage policies: Random and ABC
• Total: 32 instances (4 layouts × 4 order volumes ×
2 storage policies)
• Horizon: one four-hour shift (as in the original
study)
• Replications: one replication per parameter config-
uration
We standardise picker speed and aisle-change time
to improve comparability across layouts and policies;
the original study varied these parameters. Moreover,
we model capacity in terms of the maximum number
of concurrent orders per batch rather than weight-based
capacity, aligning with operational practice in picker-to-
parts systems.
Henn instances
• One warehouse layout
• Two storage policies: Random and ABC
• Four order arrival volumes: 40, 60, 80 and 100 or-
ders per shift
• Order size: discrete uniform U{5, . . . ,25}
• Total: 8 instances (4 order volumes × 2 storage
policies)
• Horizon: one four-hour shift (as in the original
study)
• Replications: eight independent replications per
parameter configuration
In the original instance set, picker capacity (number of
articles) and routing strategies were varied. In our im-
plementation, routing strategies are evaluated across all
combinations automatically, and capacity is modelled as
the number of concurrent orders per batch. The original
published instances enumerate 64 distinct cases. Under
our setup explained above, parameter configurations ag-
gregate to 8 core scenarios, each with 8 replications.
4.2.1. Contextualising the use of literature instances
Differences in research objectives, evaluation criteria,
capacity modelling and parameter control limit direct
comparability with Gil-Borr´as et al. (2024). Their work
develops and tests novel waiting strategies within opti-
mised online batching, while our objective is to assess
commonly used waiting strategies under FCFS batching
in practical warehouse contexts, focusing on their inter-
action with routing policies and operational parameters.
9

---

# Page 10

We employ performance indicators that capture two
core but partially conflicting operational objectives: ef-
ficiency represented by the travel distance per picked
item (mean length per item, MLPI), responsiveness
measured by the time from order arrival to completion
(mean order completion time, MOCT) alongside with
the associated tardiness relative to due dates (TARD).
In contrast, Gil-Borr´as et al. (2024) report picking time,
completion time (picking plus waiting) and maximum
arrival-to-completion time. We emphasise mean-based
measures to provide robust summaries that are less sen-
sitive to outliers under stochastic arrivals and to reflect
typical service levels in finite-shift operations.
We model capacity as the number of concurrent or-
ders per batch (order-count-based), which aligns with
operational constraints in picker-to-parts systems (e.g.,
trolley bin capacity), whereas Gil-Borr ´as et al. use
weight-based capacity. Finally, our experimental frame-
work supports controlled parameter variation (OFAT)
and multivariate interaction analysis (LHS), which are
in combination not directly supported by static literature
instances. Consequently, our study should be viewed
as complementary. It leverages the same structural in-
stance families but evaluates waiting–routing combina-
tions under practical constraints and with performance
metrics tailored to operational decision-making and to
the trade-offbetween completion time and resource util-
isation.
4.3. One-factor-at-a-time design
We conduct OFAT experiments over an eight-hour
shift. Each instance is evaluated under all combinations
of waiting and routing strategies. For each parameter
configuration, we run 100 independent replications us-
ing distinct random seeds and report sample means with
95% confidence intervals. The simulation starts from
an operational ready state: storage is fully stocked, the
picker is positioned at the depot and no order backlog
is present. Because the horizon represents a finite shift
and the initial state reflects typical warehouse readiness,
we do not discard a warm-up period and aggregate per-
formance over the full horizon.
We first define a baseline instance (Table 2) and con-
struct variants by modifying exactly one parameter at
a time while fixing all others. This design attributes
performance changes directly to the manipulated factor
and provides insights into which operational parameters
most strongly affect the relative performance of waiting
strategies.
We consider the factor levels in Table 3. Unless stated
otherwise, exactly one level per factor is active in a
given instance.
Figure 2: Graph visualisation of the baseline instance
10

---

# Page 11

Factor Level
Article distribution Random uniform
Batch capacity 4 orders
Due date End of shift
Layout size and shape 8 aisles with 16 storage locations each
Number of orders (per
shift)
1 000
Probability of order
sizes
(order lines per order)
P(X=1) = 0.80,
P(X=2) = 0.15,
P(X=3) = 0.05
Pickers 1
Storage policy Random uniform
Inter-arrival time
distribution
Poisson (Number of arrivals Poisson
distributed)
Table 2: Factor levels of the baseline instance for the OFAT design.
Article distribution. Denotes the probability of an item
appearing in an order. Random uniform assigns equal
probability across items. ABC divides items into three
classes: A (20% of items, 80% of order lines), B (30%,
15%) and C (50%, 5%). Items are sampled uniformly
within each class. When the storage policy leverages
ABC (e.g., placing A-items closer to the depot), these
class labels are aligned.
Batch capacity. Maximum number of orders per batch,
taking discrete levels {2, . . . ,10}. The baseline value of
four reflects common trolley-based picking, with one
bin per order and four bins per trolley.
Due date. Specifies the required completion time. We
consider fixed due dates (end of shift) and relative o ff-
sets (constant delay after arrival), representing typical
warehouse commitments (e.g., truck cut-o ffs, produc-
tion supply, spare parts).
Layout. Rectangular layout with parallel aisles and
cross-aisles at the top and bottom. We vary the num-
ber of locations per aisle and the number of aisles
(e.g., 16 × 8 meaning 16 positions per aisle times 8
aisles) to capture di fferences in storage capacity and
spatial scale while maintaining comparable total capac-
ity across variants.
Number of orders (per shift). Controls the arrival vol-
ume and thus significantly impacts capacity utilization.
Together with the specified inter-arrival time distribu-
tion, it determines the e ffective arrival rate, i.e. the pa-
rameter λ of the Poisson order arrival process.
Probability of order sizes (order lines per order). Dis-
crete distributions ranging from single-line to multi-line
cases, reflecting empirical order composition.
Factor Type Levels
Article
distribution
Demand
allocation
Random uniform; ABC
(A: 20% items / 80% lines,
B: 30% / 15%, C: 50% / 5%)
Batch capacity Discrete
levels
{2, 3, 4, 5, 6, 7, 8, 9, 10}
Due date Policy /
distribution
End of shift;
30 minutes after arrival;
10 minutes after arrival;
Mixture: 80% end of shift, 15%
+30 min, 5% +10 min
Layout
(locations per
aisle × aisles)
Structural
layout
16 × 8; 8 × 16; 32 × 4; 32 × 16
Number of
orders
(per shift)
Arrival
volume
{500, 600, 700, . . . ,2000} in
steps of 100
Probability of
order sizes
(order lines per
order)
Discrete
distribution
Single-line: P(X=1) = 1;
Two-mass: P(X=1) = 0.80,
P(X=2) = 0.20;
Three-mass: P(X=1) = 0.80,
P(X=2) = 0.15, P(X=3) =
0.05;
Alternative: P(X=1) = 0.60,
P(X=2) = 0.20, P(X=3) = 0.20
Pickers Resource
level
{1, 2, 3, 4}
Storage policy Assignment
policy
Random uniform; A-items near
low x; A-items near low y;
A-items closest to depot
Inter-arrival
time
distribution
Process
model
Poisson ; Wave-like pattern
V olatility
(for wave-like
pattern)
Stochasticity
factor
s ∈ {0, 0.5, 1}
Table 3: Factors and levels used in the OFAT experiments. Exactly
one level is selected for a given instance unless stated otherwise.
11

---

# Page 12

Pickers. Number of pickers. We maintain approxi-
mately constant workload per picker by fixing the ratio
of orders per picker to 1,000 in baseline settings.
Storage policy. Assignment of items to storage loca-
tions. We compare random uniform assignment with
ABC-informed placements (A-items near low x, A-
items near low y, or closest to the depot), representing
progressively more demand-aware strategies.
Inter-arrival time distribution and stochasticity. Spec-
ifies the stochastic process by which new orders occur
and its associated parameters. We implement two ar-
rival processes: Poisson distributed arrivals and a wave-
like pattern.
Wave-like pattern This process is based on the
Poisson arrival process described above. In contrast
to the baseline specification, the parameter λ of the
inter-arrival time distribution is modelled as a sinusoidal
function over time:
λ(t) = λ0
 
1 + s · sin
 2πkt
T
!!
, t ∈ [0, T], (1)
where
• λ0 = n
T is the parameter of the underlying Poisson
distribution of arrivals,
• k ∈ N+ is the number of periods (waves) in [0, T],
• s ∈ [0, 1] is the stochasticity parameter controlling
the amplitude of periodic fluctuations, and
• T denotes the total simulation time.
To ensure comparability with the standard case of
Poisson distributed arrivals when modelling wave-like
pattern, seeds ensure the use of the same orders and
each of the 100 instance replications is repeatedly sam-
pled until the number of orders in the wave-like instance
corresponds to the standard case.
4.4. Latin Hypercube Sampling
To analyse joint effects and interactions among mul-
tiple drivers of system performance, we employ a Latin
Hypercube Sampling (LHS) design over an eight-hour
shift. LHS provides stratified coverage in each marginal
distribution and improved space-filling in the joint do-
main compared with simple random sampling. Building
on the OFAT results, we select key factors that strongly
affect the performance of waiting strategies and sample
these jointly to assess the robustness of observed pat-
terns under parameter interactions.
Factors and domains. We consider five factors with the
following domains:
• Due date o ffset ∆ (minutes): continuous, ∆ ∼
U(0, 400); each order’s due date is computed as
due date = arrival time + ∆
• Number of orders n (per shift): discrete inte-
ger, n ∼ U{ 400, 1200}; we sample n via LHS on
[400, 1200] and round to the nearest integer within
bounds
• Stochasticity s: continuous, s ∼ U (0, 1); controls
the modulation strength of the wave-like order ar-
rival pattern.
• Layout length L: discrete integer, L ∈ { 5, . . . ,40}
(locations per aisle).
• Layout width W: discrete integer, W ∈ {5, . . . ,40}
(number of aisles).
Sampling design. We draw NLHS = 100 LHS design
points across the five-dimensional factor space. Contin-
uous factors (∆, s) use stratified sampling on [0, 1] with
linear mapping to target ranges. Discrete factors ( n, L,
W) map from [0, 1] to integer ranges via nearest-integer
rounding with clipping to preserve the target domains.
Each LHS design point defines one parameter configu-
ration.
For each of the NLHS = 100 design points, we run
all combinations of waiting and routing strategies. To
enable statistically reliable statements, we perform 100
replications per parameter combination. The quality of
the LHS design was verified through parameter corre-
lation analysis. The maximum absolute correlation be-
tween any two parameters was 0.268, with all variance
inflation factors (VIFs) below 1.1 (Table 4). These val-
ues confirm acceptable parameter independence, satis-
fying a central assumption of LHS methodology.
Factor R2 Tolerance VIF
Layout length 0.081 0.919 1.088
Layout width 0.072 0.928 1.078
Expected number of orders 0.003 0.997 1.003
Stochasticity 0.091 0.909 1.100
Due date offset 0.054 0.946 1.057
Table 4: Multicollinearity diagnostics for LHS parameters
Mapping to the simulation.
• Inter-arrival time distribution: Wave-like pattern
with parameters (λ0, s, k), where k = 5 denotes the
number of waves
12

---

# Page 13

• Due dates: per-order o ffset ∆ applied to realised
arrival times
• Layout: rectangular grid with width W (aisles) and
length L (locations per aisle)
• Storage policy: ABC-informed placement with A-
items located near the depot
• Article distribution: ABC demand allocation con-
sistent with the storage policy (A: 20% locations,
80% order lines; B: 30%, 15%; C: 50%, 5%)
Fixed baseline parameters. All other parameters fol-
low the OFAT baseline settings unless noted otherwise:
• Batch capacity: 4 orders
• Number of pickers: 1
• Order size probability (order lines per order): base-
line discrete mass function (see Table 2)
5. Results
This section reports the outcomes of the experimental
study. As mentioned before, we report MLPI, MOCT
and TARD (see Section 3).
5.1. Literature instances
We first analyse the Albareda and Henn instance sets
to connect our findings to the existing literature. These
instances were also employed in Gil-Borr´as et al. (2024)
and therefore provide a benchmark for grounding our
results. In contrast to Gil-Borr ´as et al., who focus
on picking time, completion time (picking plus wait-
ing) and maximum turnover time, we evaluate MLPI,
MOCT and TARD. Numerical values are therefore not
directly comparable, the results should be viewed as
complementary.
5.1.1. Albareda dataset
Routing has a strong and systematic influence on
all KPIs. Across all instances and waiting policies,
Nearest Neighbour (NNH) yields the best performance,
followed by S-shape (SSH) and Return (RET), while
Largest Gap (LAG) performs worst. Relative di ffer-
ences are substantial: compared with NNH, MLPI and
MOCT under LAG increase by roughly 40–60%, and
TARD grows by about an order of magnitude, albeit at
low absolute levels.
Waiting policies have a smaller but consistent effect.
Waiting for full batches (W) minimises MLPI, whereas
more reactive policies (Waiting for n orders in a batch;
hereinafter referred to as WaitingOrderCount n and ab-
breviated as WOC n respectively) reduce MOCT and
TARD. The spread between best and worst waiting rules
is on the order of 10–15% for MLPI and only a few per-
cent for MOCT; routing choice thus dominates the per-
formance differences which aligns with the findings of
Gil-Borr´as et al.
Warehouse parameters a ffect absolute performance
and, in some cases, the preferred waiting rule. ABC
storage reduces all three KPIs markedly compared with
random storage, and changes the best waiting–routing
combination (from WOC 3+NNH under random stor-
age to WOC 2+NNH under ABC). Layouts with shorter
aisles and moderate width perform best, whereas lay-
outs with long aisles or large spatial extent substantially
increase MOCT and TARD. Increasing order volume
improves MLPI but worsens MOCT and TARD, reflect-
ing the usual workload–e fficiency trade-offwhich was
also demonstrated by Gil-Borr´as et al.
5.1.2. Henn dataset
The Henn instances confirm these patterns under a
different layout and arrival regime. SSH and NNH
clearly outperform RET and LAG; differences between
SSH and NNH are small (a few percent) for MLPI and
MOCT, while both heuristics strongly dominate the in-
ferior routing strategies.
Waiting policies again have a secondary but notice-
able effect. Waiting for full batches minimises MLPI,
while WOC 1 typically minimises MOCT. Immediate
dispatch without batching performs worst in all KPIs.
Depending on storage policy and order volume, either
W or WOC 3 yields the lowest TARD.
As in the Albareda instances, ABC storage sub-
stantially improves performance: MLPI is reduced by
around 15%, MOCT by more than 70%, and TARD by
approximately a factor of five relative to random stor-
age. Higher order volumes reduce MLPI but strongly
increase MOCT and TARD; at the highest volume level,
average TARD reaches several minutes, and differences
between strategy combinations become pronounced.
5.2. OFAT experiments
In the OFAT experiments, we systematically vary one
parameter at a time around a common baseline and eval-
uate all combinations of waiting and routing strategies
over an eight-hour shift.
5.2.1. Baseline standard case
In the baseline configuration, the combination
WOC 1+NNH provides the best compromise be-
13

---

# Page 14

Factor Domain type Level range LHS mapping (from u ∼ U(0, 1))
Due date offset ∆ (seconds) Continuous [0 , 400] ∆ = 400 · u
Number of orders n (per shift) Discrete integer {400, . . . ,1200} n = clipround(400+800·u), 400, 1200
Stochasticity s (wave) Continuous [0 , 1] s = u
Layout length L (locations per aisle) Discrete integer {5, . . . ,40} L = clipround(5 + 35 · u), 5, 40
Layout width W (aisles) Discrete integer {5, . . . ,40} W = clipround(5 + 35 · u), 5, 40
Table 5: LHS factors, domains, target ranges and mapping from the unit hypercube. For discrete domains, rounding to the nearest integer and
clipping to bounds preserve admissibility and approximate stratification.
tween responsiveness and service (MOCT and TARD),
whereas W+NNH minimises MLPI. Across all strategy
combinations, the ratio between worst and best perfor-
mance is about 3 for MOCT, 9 for TARD and 1.8 for
MLPI, illustrating the operational relevance of strategy
choice.
5.2.2. Article distribution
Switching from uniformly random to ABC demand
distribution reduces MOCT by roughly 10-11% and
MLPI by about 3–6% on average, with non-overlapping
confidence intervals. NNH remains the best routing
heuristic; WOC 1 minimises MOCT, while W min-
imises MLPI under both demand patterns. Relative
performance differences between strategies are similar
across demand distributions, but ABC demand achieves
lower mean KPI values at slightly higher variability.
5.2.3. Batch capacity
Batch capacity has a substantial impact on all KPIs.
MLPI decreases monotonically as batch capacity in-
creases, reflecting improved route consolidation. In
contrast, MOCT exhibits a clear interior minimum at
moderate capacities (around 5 orders per batch), where
the trade-offbetween batching benefits and waiting de-
lay is most favourable. For MLPI, NNH combined with
W (or WOC 8/WOC 9 at very large capacities) per-
forms best; for MOCT and TARD, WOC 1+NNH is
consistently superior. The spread between the best and
worst strategy combinations increases with batch capac-
ity for MLPI and is smallest at medium capacities for
MOCT and TARD.
5.2.4. Due dates
Due dates a ffect only TARD; MLPI and MOCT re-
main unchanged across different due date settings for a
given strategy combination, which serves as a validity
check. Tight due dates (small o ffsets) lead to non-zero
TARD for most strategies, whereas su fficiently large
offsets eliminate TARD entirely. WOC 1+NNH consis-
tently minimises TARD across all offset values. At very
strict due dates, the ratio between worst and best strate-
gies can reach a factor of three in TARD, and the best
combination improves TARD by more than 50% rela-
tive to the average over all strategies and by a similar
magnitude relative to full-batch waiting.
5.2.5. Layout
All layout variants significantly a ffect performance.
The compact layout with short but more aisles (8x16)
yields the lowest MLPI, MOCT and TARD, while lay-
outs with long aisles and/or very large warehouse foot-
prints lead to substantial increases in all KPIs. NNH
is the best routing strategy for all layouts. To min-
imise MLPI, W +NNH is best across layouts; to min-
imise MOCT and TARD, WOC 1+NNH performs best
in moderate-size layouts, while slightly di fferent wait-
ing rules (e.g., WOC 2 or WOC 3) were better in the
large layout. In the most unfavourable layouts, the po-
tential improvement between average and best strategy
combination is particularly high, while the difference to
full batch waiting becomes smaller.
5.2.6. Number of orders
Order volume strongly influences performance. In-
creasing the expected number of orders per shift reduces
MLPI but increases MOCT and TARD once a certain
volume threshold is exceeded. NNH remains the best
routing strategy for all arrival rates. For waiting poli-
cies, WOC 1 is best for MOCT and TARD at low to
moderate arrival rates; at very high arrival rates, di ffer-
ences between waiting rules diminish, and WOC 2 or
WOC 3 can become slightly better. For MLPI, W is
best at low to medium volumes, with small di fferences
at higher volumes. Performance spreads between strat-
egy combinations are largest at intermediate arrival rates
while here too, the difference to full batch processing is
becoming smaller.
5.2.7. Order size probability distribution
Order size probability distributions have opposing ef-
fects on MLPI and MOCT. A high share of single-line
14

---

# Page 15

orders reduces MOCT but increases MLPI; broader or-
der size probability distributions (more multi-line or-
ders) have the opposite e ffect. Across all distributions,
NNH remains the best routing strategy; WOC 1+NNH
minimises MOCT and TARD, while W +NNH min-
imises MLPI. Di fferences in mean performance be-
tween the reference distribution and the alternatives are
significant in almost all cases, while relative perfor-
mance ranking of strategies remains stable.
5.2.8. Number of pickers
We analyse systems with 1–4 pickers, adjusting order
volume to keep workload per picker approximately con-
stant. Increasing the number of pickers improves time-
based KPIs: compared with a single picker, four pickers
reduce average MOCT by about one third and TARD by
more than half. MLPI changes only marginally. NNH
remains the best routing strategy; WOC 1 is the best
waiting rule for MOCT and TARD for all picker counts,
while W (or WOC 3 at higher picker numbers) min-
imises MLPI. Variability (measured by the coefficient of
variation) decreases with the number of pickers across
all KPIs.
5.2.9. Storage policy
Three ABC-based storage policies are compared with
random uniform storage. All ABC policies significantly
reduce MOCT, MLPI and TARD relative to random uni-
form storage. On average, improvements in MOCT and
MLPI are on the order of 25–35% and 15–20%, respec-
tively. NNH is the best routing strategy for all poli-
cies; WOC 1 is best for MOCT and TARD, and W is
best for MLPI. When combined with the best strategy
choices, ABC storage policies yield substantially larger
gains than under random storage, especially for TARD.
5.2.10. Order arrival process
We compare a Poisson and wave-like arrival process
with di fferent stochasticity parameters. As expected,
wave 0, which converge to the Poisson distributed case,
do not differ significantly from the reference. Strongly
time-varying wave-like patterns substantially increase
MOCT. MLPI is only weakly a ffected by arrival pat-
tern, whereas TARD improves for most patterns but re-
mains very small in absolute terms. Across all arrival
processes, NNH is the best routing heuristic; WOC 1
minimises MOCT and TARD, and W minimises MLPI.
Strategy ranking is robust, even though absolute perfor-
mance levels vary with the arrival pattern.
5.3. Latin Hypercube experiments
The LHS experiment comprises 2,000 simulation
configurations (100 parameter configurations× 20 strat-
egy combinations) over an eight-hour horizon, each
with 100 replications, resulting in a total of 200,000
simulation runs. Table 6 summarises the factor level
ranges. Mean performance levels across all runs are
3,672 s for MOCT, 30.1 length units for MLPI and
3,497 s for TARD, reflecting the inclusion of large and
dense layouts and a wide range of workload conditions.
Factor Minimum Maximum
Expected number of orders 407 1,197
Stochasticity (for wave-like) 0.003 0.992
Due date offset (s) 3.8 397.9
Layout length (locations) 5 40
Layout width (aisles) 5 40
Table 6: Factor level ranges in the LHS experimental design
Across all configurations, NNH again achieves the
best performance for all three KPIs. SSH and LAG
yield the worst MOCT /TARD and MLPI, respectively.
At the level of individual strategies, worst-to-best differ-
ences reach roughly 200% for MOCT, 217% for TARD
and 60% for MLPI. Waiting policies have smaller yet
non-negligible effects: WOC 1 minimises MOCT and
TARD, whereas W minimises MLPI. Fig. 3 compares
the results at the strategy level for MOCT and MLPI.
Correlation analysis (Fig. 4) and multivariate regres-
sion (Table 7) indicate that layout geometry is the domi-
nant driver of performance. Layout width and length to-
gether explain a large share of the variance in all KPIs,
with width having the strongest e ffect on MLPI. Ex-
pected order volume also has a significant positive effect
on MOCT and TARD and a moderate negative effect on
MLPI. In contrast, demand stochasticity and due date
offset have negligible e ffects across all metrics within
the considered ranges.
Factor MOCT TARD MLPI
β (SE) β (SE) β (SE)
Expected orders 0 .501*** 0 .501*** −0.176***
Stochasticity −0.020 −0.019 −0.005
Due date offset −0.005 −0.024† 0.010
Layout length 0 .372*** 0 .370*** 0 .450***
Layout width 0 .552*** 0 .550*** 0 .732***
Table 7: Standardised regression coefficients for LHS factor levels
Strategy robustness, measured via the coe fficient of
variation across factor levels, indicates a trade-o ffbe-
tween performance and robustness: the globally best-
15

---

# Page 16

Figure 3: Mean performance of all strategy combinatons for MOCT
and MLPI
Figure 4: Correlations between factors and KPIs
performing strategies are not the most robust, particu-
larly with respect to TARD. Nevertheless, NNH com-
bined with either WOC 1 or W offers a favourable bal-
ance between performance and robustness across the ex-
plored factor level space.
6. Discussion
This section interprets the computational findings in
light of the existing literature. We first discuss how our
results relate to prior work, in particular the studies by
Gil-Borr´as et al. using the instance sets of Albareda and
Henn, and then synthesise insights from the OFAT and
LHS experiments.
6.1. Relation to literature-based instances
Our replication and extension of the Albareda and
Henn instance families confirm several qualitative find-
ings of Gil-Borr´as et al., while also revealing differences
driven by modelling choices.
First, by harmonising simulation parameters across
literature instances—standardising picker speed, aisle-
change time and capacity modelling—instances become
directly comparable. Under this unified setting, the rel-
ative performance ranking of routing heuristics changes
compared with the original studies: Nearest Neigh-
bour and S-Shape systematically outperform Largest
Gap and Return in our FCFS-batching context. This
indicates that the superiority of specific routing poli-
cies is not an intrinsic property of the layout alone but
depends on the interplay of speed parameters, capac-
ity constraints (weight-based versus order-count-based)
and batching logic.
Second, our performance indicators differ from those
reported by Gil-Borr ´as et al. While they focus on
picking time, completion time (picking plus waiting)
and maximum turnover time, we emphasise mean order
completion time (MOCT), mean length per item (MLPI)
and tardiness (TARD). The use of mean-based measures
is particularly relevant in online settings with stochas-
tic arrivals, where maxima are highly sensitive to out-
liers and may not reflect typical system behaviour. Ap-
parent discrepancies in conclusions across studies thus
stem less from conflicting evidence than from di fferent
modelling choices, evaluation metrics and application
contexts.
Overall, our findings should be viewed as comple-
mentary to the existing literature. Using the same
structural instance families, we show that, under op-
erationally realistic FCFS batching, relatively simple
routing and waiting rules can deliver substantial perfor-
mance gains, and that the relative importance of routing,
16

---

# Page 17

waiting and storage policies depends strongly on how
speed, capacity and objectives are modelled.
6.2. Insights from OFAT experiments
The OFAT experiments isolate the impact of individ-
ual factors on system performance, allowing a more nu-
anced interpretation than is possible with static litera-
ture instances.
Due dates and service pressure. Due dates, by con-
struction, affect only tardiness, not distance or comple-
tion time for a given strategy combination. Our exper-
iments confirm this and reveal how sensitive tardiness
is to due-date tightness. For moderately tight o ffsets
(e.g., 300 s), the combination WOC 1 with NNH elim-
inates TARD, whereas full-batch waiting (W) requires
substantially larger o ffsets (e.g., 600 s) to achieve the
same. At very tight offsets (e.g., 180 s), tardiness under
WOC 1 with NNH can exceed the level observed when
all orders are due at shift end, highlighting the extreme
service pressure imposed by stringent due dates.
Layout. The layout experiments show that structural
design and dynamic congestion interact in important
ways. In small and medium layouts (e.g., 8 × 16,
16 × 8, 32 × 4 locations), adaptive waiting policies
(WOC 1–WOC 3) substantially improve MOCT and
TARD compared with full-batch waiting. In contrast,
in the large 32 × 16 layout, improvements over W are
almost negligible.
This pattern is consistent with persistent backlog in
large layouts. When the system is continuously con-
gested, batches are almost always filled, so policies such
as WOC 1 effectively behave like “always full” waiting.
In such regimes, the influence of the waiting strategy is
structurally dampened by continuous backlog, whereas
routing retains its effect on travel distance and comple-
tion time.
Order volume. Order volume simultaneously a ffects
consolidation potential and congestion. As expected,
MLPI decreases monotonically with higher arrival rates,
reflecting improved route consolidation. At the same
time, MOCT and TARD increase sharply beyond cer-
tain thresholds. A key insight is that the relative advan-
tage of adaptive waiting policies over full-batch wait-
ing decreases steadily as order volume increases: when
comparing the best strategy combination with W, per-
centage improvements in MOCT and TARD shrink with
higher load. Under high utilisation, the picker operates
at or near capacity, leaving limited scope for waiting
rules to improve responsiveness.
Number of pickers. The multi-picker experiments show
that, keeping the load per picker approximately con-
stant, additional pickers reduce MOCT and TARD and
increase robustness. The coe fficients of variation for
all KPIs decrease with more pickers, indicating greater
operational stability. At the same time, MLPI changes
only marginally and not significantly between one and
four pickers for the best strategy combinations. Addi-
tional labour therefore complements, but does not re-
place, structural and policy improvements; routing and
batching decisions remain important. In the context
of these observations, it should be critically noted that
wide corridors are assumed and therefore no blocking
effects were simulated.
Storage policy. The storage policy analysis yields two
noteworthy insights. First, the finding that the Re-
turn heuristic performs best for MLPI under the “A to
Y” policy is consistent with the concentration of high-
frequency items at low y-coordinates, where simple
backtracking along the same aisle reduces unnecessary
traversal. Second, ABC-based storage policies do not
only improve average performance, they also increase
the performance spread between average and best strat-
egy combinations. This indicates that ABC storage in-
creases the strategic advantage obtainable through well-
chosen routing and waiting choices.
Arrival distributions. The experiments with wave-like
arrival processes largely confirm intuitive expectations.
It leads to higher MOCT due to pronounced demand
peaks. For wave-like pattern with s = 0, the process
converge to the Poisson distributed case; their confi-
dence intervals clearly overlap, validating both the im-
plementation and the conceptual reasoning. In both
cases, the relative ranking of routing and waiting strate-
gies remains stable.
6.3. Insights from the Latin hypercube sampling exper-
iments
The Latin hypercube sampling (LHS) experiments
extend the OFAT analysis by enabling the examination
of joint effects and interactions between key design and
control factors across a wide range of operating condi-
tions. They thereby build on the OFAT results, focusing
on those factors previously identified as most relevant
for waiting strategies and assessing their combined im-
pact.
The LHS results indicate that the dominance of struc-
tural design is not an artefact of the OFAT setting but
persists in realistic multivariate environments. Over-
all, the relationships observed in the OFAT experiments
17

---

# Page 18

are confirmed and remain robust under interaction. The
only notable deviation concerns the layout configura-
tion: whereas the 8x16 layout with more but short aisles
performed best in the OFAT experiments, this result
was not confirmed in the LHS. Instead, the LHS experi-
ments highlight layout length and width as the dominant
drivers of the considered KPIs. Their standardised re-
gression coefficients are substantially larger than those
of the other factors, confirming that geometric design
choices fundamentally constrain what can be achieved
through operational policies. Expected order volume
also retains a strong influence on time-based measures
and a moderate, beneficial effect on MLPI through im-
proved consolidation. In contrast, once layout and vol-
ume are controlled for, neither demand stochasticity nor
due-date slack exhibit statistically significant marginal
effects.
A second insight is that strategy e ffects are robust
but clearly second-order relative to structural factors.
Across the entire factor space, NNH consistently yields
the best values for all three KPIs, and inferior routing
heuristics incur sizeable penalties in both distance and
time. Waiting strategies have a smaller but still system-
atic impact: poor waiting rules can increase MOCT and
TARD by more than ten percent relative to the best rule,
and MLPI by around a quarter. Importantly, these ef-
fects remain visible even when layout, volume and due
dates vary simultaneously, indicating that routing and
waiting policies are not neutralised by structural hetero-
geneity.
Third, the LHS analysis highlights a trade-o ffbe-
tween performance and robustness. Strategies that min-
imise average MOCT or MLPI across all scenarios tend
to exhibit higher variability, especially in TARD, than
more conservative alternatives. No single strategy is
uniformly robust across the entire factor space; instead,
different strategies occupy different positions on the per-
formance–robustness frontier. This has direct implica-
tions for practice: a strategy that looks suitable under
nominal conditions may be fragile when the system op-
erates outside its design point, whereas slightly subopti-
mal strategies can offer more stable performance under
factor level uncertainty.
A natural question is to what extent these LHS-based
insights are generalisable beyond the specific experi-
mental setting. On the one hand, the LHS design de-
liberately spans a broad and stratified factor level space,
covering a wide range of layouts, order volumes, arrival
patterns and due-date o ffsets. The consistency of the
main patterns across this space—particularly the dom-
inance of layout and workload e ffects and the stable
ranking of routing and waiting strategies—suggests that
the identified strategic hierarchy is not tied to a narrow
set of assumptions. On the other hand, several mod-
elling choices restrict external validity. The analysis
is confined to rectangular, single-block layouts with a
single depot, a specific family of routing heuristics and
FCFS-based batch building; real warehouses may fea-
ture multi-block designs, multiple depots, implemented
business logic, more complex batching rules and addi-
tional sources of congestion (e.g., interference between
pickers or replenishment operations). Moreover, the
LHS factors vary within ranges that are representative
of typical picker-to-parts systems, but do not include
extreme configurations such as highly unbalanced SKU
popularity or strongly time-varying service-level con-
straints. The LHS results should therefore be interpreted
as evidence for robust qualitative patterns rather than as
precise quantitative predictions for any individual ware-
house. We expect the strategic ordering of levers (lay-
out, routing, storage, batching and waiting) and the ex-
istence of performance–robustness trade-o ffs to carry
over to other manual picker-to-parts settings, especially
where order sizes, arrival volumes and layout scales are
in a similar range. At the same time, applying these
insights to a specific facility will require calibration of
factor level ranges and, ideally, problem-specific sim-
ulation to quantify the magnitude of e ffects under the
local operating conditions. Overall, the LHS experi-
ments provide a global perspective that validates and
strengthens the OFAT-based conclusions. They confirm
the strategic hierarchy identified in this study: layout
and workload are primary levers, followed by routing,
storage, batching and waiting, and show that this order-
ing remains valid when multiple factors interact. At the
same time, they reveal that within this hierarchy, ware-
house managers face genuine trade-o ffs between opti-
mising average performance and ensuring robustness
across a broad range of operating conditions.
Table 8 summarises the main qualitative insights
from the literature-based, OFAT and LHS analyses.
7. Managerial implications
Building on these findings, we now translate the iden-
tified strategic hierarchy and trade-o ffs into actionable
guidelines for warehouse managers for the design and
operation of manual picker-to-parts warehouses.
1. Prioritise layout and storage design. Layout
width and length are the dominant performance
drivers, with width having the strongest e ffect on
travel e fficiency. Where feasible, layouts with
18

---

# Page 19

Table 8: Synthesis of main qualitative findings
Aspect Key insights (keywords)
Relation to literature-based instances
Routing and modelling Harmonised parameters change routing rank-
ing; NNH, S-Shape > Largest Gap, Re-
turn; routing performance depends on lay-
out–speed–capacity–batching interplay.
Performance measures Our MOCT /MLPI/TARD complement prior
picking-/completion-/max-time KPIs; di ffer-
ences mainly due to objectives and context,
not conflicting evidence.
Insights from OFAT experiments
Due dates TARD highly sensitive to slack; moder-
ate waiting (WOC 1 + NNH) can eliminate
TARD for moderate slack; tight deadlines pe-
nalise W strongly.
Layout Small /medium layouts: adaptive waiting im-
proves MOCT /TARD; large layouts with
backlog: waiting e ffects small, routing dom-
inates.
Order volume Higher volume ⇒ lower MLPI (better con-
solidation), higher MOCT /TARD; benefit of
adaptive waiting shrinks with utilisation.
Number of pickers More pickers ⇒ lower MOCT/TARD, lower
variability; MLPI almost unchanged; labour
complements but does not replace policies.
Storage policy ABC storage improves averages and enlarges
gap between good and poor routing/waiting.
Arrival patterns Wave arrivals: higher MOCT, same strategy
ranking
Insights from LHS experiments
Structural dominance Layout geometry and order volume: largest
effects on all KPIs; confirm hierarchy of struc-
tural over policy levers.
Strategy effects NNH best across factor space; waiting rules
second-order but relevant; poor waiting>10%
worse in MOCT/TARD, ≈25% in MLPI.
Performance–robustness
trade-off
High-performance strategies often higher
TARD variability; no uniformly robust policy;
performance–robustness frontier.
External validity Robust qualitative patterns for single-block
picker-to-parts; quantitative use requires
facility-specific calibration/simulation.
fewer, longer aisles should be preferred over con-
figurations with many short aisles. In addition,
ABC-based storage aligned with demand frequen-
cies systematically improves both distance-related
and time-based KPIs.
2. Adopt e ffective routing heuristics. Simple
heuristics such as Nearest Neighbour or S-Shape
consistently outperform Largest Gap and Return
in the studied settings. Given their substantial im-
pact on MLPI and MOCT and the low implemen-
tation effort, the choice of routing policy is a high-
leverage decision and should be addressed before
fine-tuning other control parameters.
3. Use moderate batch capacities and waiting
rules. For typical picker-to-parts systems, medium
batch capacities (around 4–6 orders) and order-
count-based waiting rules such as WOC 1 or
WOC 2 provide a favourable balance between effi-
ciency and responsiveness. Waiting for full batches
(W) minimises travel distance but increases com-
pletion times and tardiness, particularly under tight
due dates.
4. Recognise regime-dependent benefits of wait-
ing strategies. Adaptive waiting policies o ffer
the greatest improvements under moderate load
and in smaller or medium-sized layouts. In large,
heavily loaded warehouses with persistent back-
log, their incremental benefit over simple rules di-
minishes, as batches are nearly always filled and
waiting rules e ffectively degenerate to full-batch
behaviour.
5. Exploit synergies between storage, routing and
waiting. ABC storage not only improves average
performance but also amplifies the value of good
routing and waiting strategies. Combining ABC-
based storage with Nearest Neighbour routing and
moderate waiting rules is particularly effective and
should be considered as an integrated design and
control decision.
6. Use additional pickers to increase stability,
not to replace policy design. Adding pickers
while keeping the load per picker constant reduces
MOCT and TARD and improves robustness, but
has only a modest e ffect on travel distance. Con-
sideration should therefore be given to deploy-
ing employees in operational picking at short no-
tice during periods of high workload, withdrawing
them from other areas of the business if necessary.
Additional labour therefore complements, but does
not substitute, careful choices of layout, storage,
routing and waiting policies.
8. Conclusion
This paper has investigated the performance of wait-
ing strategies in online order picking under dynami-
cally arriving customer orders. Building on and ex-
tending the emerging literature on time-window-based
batching and interventionist routing, we developed a
modular discrete-event simulation model and evaluated
combinations of waiting and routing policies across
literature-based, OFAT and Latin Hypercube Sampling
(LHS) experiments. Our contribution is twofold. First,
we provide a comprehensive empirical evaluation of a
broad set of waiting strategies, including an immediate-
dispatch policy that represents an extreme case of min-
imising idle time at the cost of highly uncertain future
batch composition and is therefore not comprehensive.
We analyse these strategies under systematically var-
ied, practically relevant conditions, covering warehouse
19

---

# Page 20

layout, storage policy, order size and volume, number
of pickers, and di fferent arrival processes and due-date
settings. Second, we combine a one-factor-at-a-time
(OFAT) experimental design with an LHS approach to
study both isolated factor effects and multi-factor inter-
actions. This allows us to quantify the trade-offbetween
responsiveness (MOCT) and efficiency (MLPI), identify
regimes in which waiting strategies are beneficial, and
assess the robustness and generalisability of our find-
ings across a wide parameter space. The results show
that routing strategies have a substantially larger im-
pact on performance than waiting policies, with Near-
est Neighbour and S-Shape consistently outperforming
Largest Gap and Return across all experimental settings.
Waiting rules nonetheless have a systematic, second-
order effect: moderate order-count-based rules such as
WOC 1 and WOC 2 provide attractive compromises
between travel e fficiency and completion times, while
full-batch waiting mainly minimises distance at the ex-
pense of responsiveness. Structural parameters, partic-
ularly layout width and length, as well as order vol-
ume, emerge as the dominant drivers of all KPIs in both
OFAT and LHS experiments, whereas demand stochas-
ticity and moderate changes in due-date slack play only
a minor role once layout and workload are controlled
for. From a practical perspective, the study suggests
a clear hierarchy of design and control levers: lay-
out and storage assignment, followed by routing, have
the strongest influence on performance; batch capacity
and waiting policies offer additional, but more context-
dependent improvements. The LHS experiments con-
firm that this hierarchy remains valid when parameters
vary jointly within realistic ranges, and that strategies
optimised for mean performance are not necessarily the
most robust across all operating conditions. The study
has several limitations that point to avenues for future
research. First, we focus on FCFS-based batch build-
ing and do not jointly optimise batching, routing and
waiting decisions. Integrating more advanced heuris-
tics or metaheuristics with the proposed waiting and
interventionist policies would provide further insight
into their combined potential. Second, we consider
non-interacting pickers and do not model congestion
effects between multiple workers or interactions with
other warehouse resources (e.g., replenishment). Ex-
tending the model to multi-picker systems with shared
aisles and explicit congestion or two-stage picking sys-
tems may alter the relative importance of routing and
waiting decisions. Third, our analysis concentrates on
pure online routing rules and does not explore more so-
phisticated, stochasticity-enriched control policies that
could adapt over time to changing demand patterns. Fu-
ture work could therefore address the joint optimisa-
tion of batching, routing and waiting decisions under
service-level constraints, and investigate data-driven or
reinforcement learning approaches for dynamic control.
In addition, applying the proposed framework to em-
pirical data from specific industries (e.g., e-commerce,
spare parts, grocery) would further validate the findings
and support the development of sector-specific design
guidelines.
Taken together, our results indicate that waiting
strategies yield a favourable trade-o ffbetween order
responsiveness and e fficiency primarily in small to
medium-sized layouts, under low to medium utilisa-
tion and with moderately tight due dates. In these
regimes, moderate order-count-based waiting rules such
as WOC 1 or WOC 2, combined with Nearest Neigh-
bour routing, substantially reduce MOCT and TARD
at only modest penalties in MLPI. Under high work-
loads or in large layouts with persistent backlog, batches
are almost always full and the e ffect of waiting poli-
cies largely vanishes, so that routing and storage de-
cisions dominate performance. Thus, deliberate wait-
ing is most e ffective in environments with variable
workloads and non-saturated capacity, whereas in near-
saturated systems the scope for improving the respon-
siveness–efficiency trade-o ffthrough waiting rules is
structurally limited.
Overall, the results support the use of simple, inter-
pretable waiting and routing rules as e ffective and ro-
bust tools for managing online order picking systems,
provided that they are embedded in well-designed lay-
outs and combined with appropriate storage policies and
batch capacities.
Acknowledgements
This publication was produced as part of the research
project ‘Data- and target-driven sequential decision-
making for time-dynamic logistics systems’, which was
funded by the Deutsche Forschungsgemeinschaft (DFG,
German Research Foundation) – 502552827.
References
Albareda-Sambola, M., Alonso-Ayuso, A., Molina, E., De Blas, C.S.,
2009. V ARIABLE NEIGHBORHOOD SEARCH FOR ORDER
BATCHING IN A W AREHOUSE. Asia-Pacific Journal of Op-
erational Research 26, 655–683. URL: https://www.worlds
cientific.com/doi/abs/10.1142/S0217595909002390 ,
doi:10.1142/S0217595909002390.
Bukchin, Y ., Khmelnitsky, E., Yakuel, P., 2012. Optimizing a dynamic
order-picking process. European Journal of Operational Research
219, 335–346. URL: https://linkinghub.elsevier.com/
20

---

# Page 21

retrieve/pii/S0377221711011350, doi:10.1016/j.ejor.2
011.12.041.
Casella, G., V olpi, A., Montanari, R., Tebaldi, L., Bottani, E., 2023.
Trends in order picking: a 2007–2022 review of the literature. Pro-
duction & Manufacturing Research 11, 2191115. URL: https:
//www.tandfonline.com/doi/full/10.1080/21693277.
2023.2191115, doi:10.1080/21693277.2023.2191115.
Chew, E.P., Tang, L.C., 1999. Travel time analysis for general item
location assignment in a rectangular warehouse. European Journal
of Operational Research 112, 582–597. URL: https://www.sc
iencedirect.com/science/article/pii/S03772217970
04165, doi:10.1016/S0377-2217(97)00416-5 .
De Koster, R., Le-Duc, T., Roodbergen, K.J., 2007. Design and
control of warehouse order picking: A literature review. Eu-
ropean Journal of Operational Research 182, 481–501. URL:
https://linkinghub.elsevier.com/retrieve/pii/S
0377221706006473, doi:10.1016/j.ejor.2006.07.009.
D’Haen, R., Ramaekers, K., Archetti, C., Braekers, K., 2024. In-
tegrating order picking and vehicle routing decisions in a dy-
namic e-commerce setting. Computers & Operations Research
170, 106762. URL: https://linkinghub.elsevier.com/
retrieve/pii/S030505482400234X, doi:10.1016/j.cor.20
24.106762.
Giannikas, V ., Lu, W., Robertson, B., McFarlane, D., 2017. An in-
terventionist strategy for warehouse order picking: Evidence from
two case studies. International Journal of Production Economics
189, 63–76. doi: 10.1016/j.ijpe.2017.04.002.
Gil-Borr´as, S., Pardo, E.G., Alonso-Ayuso, A., Duarte, A., 2020.
Fixed versus variable time window warehousing strategies in real
time. Progress in Artificial Intelligence 9, 315–324. URL: https:
//link.springer.com/10.1007/s13748- 020- 00215-1 ,
doi:10.1007/s13748-020-00215-1 .
Gil-Borr´as, S., Pardo, E.G., Jim ´enez, E., S ¨orensen, K., 2024. The
time-window strategy in the online order batching problem. Inter-
national Journal of Production Research 62, 4446–4469. URL: ht
tps://www.tandfonline.com/doi/full/10.1080/00207
543.2023.2263884, doi:10.1080/00207543.2023.2263884.
Gu, J., Goetschalckx, M., McGinnis, L.F., 2007. Research on ware-
house operation: A comprehensive review. European Journal of
Operational Research 177, 1–21. doi: 10.1016/j.ejor.2006.
02.025.
Henn, S., 2012. Algorithms for on-line order batching in an order
picking warehouse. Computers & Operations Research 39, 2549–
2563. URL: https://linkinghub.elsevier.com/retrieve
/pii/S0305054812000020, doi:10.1016/j.cor.2011.12.01
9.
Lorenz, C., Otto, A., Gendreau, M., 2024. On picking operations in
e-commerce warehouses: Insights from the complete-information
counterpart. URL: http://arxiv.org/abs/2410.14316 .
arXiv:2410.14316 [math].
Lorenz, C., Otto, A., Gendreau, M., 2025. Picking Operations
in Warehouses With Dynamically Arriving Orders: How Good
is Reoptimization? Networks 86, 157–173. URL: https:
//onlinelibrary.wiley.com/doi/10.1002/net.22281 ,
doi:10.1002/net.22281.
Lu, W., McFarlane, D., Giannikas, V ., Zhang, Q., 2016. An algo-
rithm for dynamic order-picking in warehouse operations. Eu-
ropean Journal of Operational Research 248, 107–122. URL:
https://linkinghub.elsevier.com/retrieve/pii/S
0377221715006281, doi:10.1016/j.ejor.2015.06.074.
Mohring, U., Jacobi, C., Furmans, K., Stolletz, R., 2024. Managing
cutoff-based shipment promises for order fulfilment processes in
warehousing. OR Spectrum 46, 513–543. URL: https://link
.springer.com/10.1007/s00291-023-00739-7 , doi:10.1
007/s00291-023-00739-7 .
Pardo, E.G., Gil-Borr´as, S., Alonso-Ayuso, A., Duarte, A., 2024. Or-
der batching problems: Taxonomy and literature review. Euro-
pean Journal of Operational Research 313, 1–24. URL: https:
//linkinghub.elsevier.com/retrieve/pii/S03772217
23001534, doi:10.1016/j.ejor.2023.02.019.
Ratliff, H.D., Rosenthal, A.S., 1983. Order-Picking in a Rectangular
Warehouse: A Solvable Case of the Traveling Salesman Problem.
Operations Research 31, 507–521. URL: https://pubsonline
.informs.org/doi/10.1287/opre.31.3.507, doi:10.1287/
opre.31.3.507.
Van Nieuwenhuyse, I., de Koster, R.B.M., 2009. Evaluating order
throughput time in 2-block warehouses with time window batch-
ing. International Journal of Production Economics 121, 654–664.
URL: https://www.sciencedirect.com/science/articl
e/pii/S0925527309000723 , doi:10.1016/j.ijpe.2009.01
.013.
Xu, X., Liu, T., Li, K., Dong, W., 2014. Evaluating order throughput
time with variable time window batching. International Journal of
Production Research 52, 2232–2242. URL: http://www.tand
fonline.com/doi/abs/10.1080/00207543.2013.849009 ,
doi:10.1080/00207543.2013.849009.
Zhang, J., Wang, X., Chan, F.T., Ruan, J., 2017. On-line order batch-
ing and sequencing problem with multiple pickers: A hybrid rule-
based algorithm. Applied Mathematical Modelling 45, 271–284.
doi:10.1016/j.apm.2016.12.012. num Pages: 14.
21
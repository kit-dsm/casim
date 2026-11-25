# Page 1

https://pubsonline.informs.org/journal/ijoc
Submitted toINFORMS Journal on Computing
INFORMS JOURNAL ON COMPUTING
Vol. 00, No. 0, Xxxxx 0000, pp. 000–000
ISSN 0899-1499, EISSN 1526-5528
Context-Aware Synthesis of Optimization
Pipelines for Warehouse Optimization
Janik Bischoffa , Anne Meyera , Uta Mohringb , Fabian Dunkec , Maximilian Barlangd , ¨Ozge Nur
Subasc, Hadi Kutabia , Stefan Nickelc , Kai Furmansd
aInstitute for Information Management in Engineering, Karlsruhe Institute of Technology, 76133 Karlsruhe, Germany, janik.bischoff@kit.edu,
anne.meyer@kit.edu, hadi.kutabi@kit.edu
bDepartment of Business Administration, University of Zurich, 8032 Zurich, Switzerland, uta.mohring@business.uzh.ch
cInstitute for Operations Research, Karlsruhe Institute of Technology, 76131 Karlsruhe, Germany, dunke@kit.edu, oezge.subas@kit.edu,
stefan.nickel@kit.edu
dInstitute for Material Handling and Logistics, Karlsruhe Institute of Technology, 76131 Karlsruhe, Germany, maximilian.barlang@kit.edu,
kai.furmans@kit.edu
Authors are encouraged to submit new
papers to INFORMS journals by means
of a style file template, which includes
the journal title. However, use of a tem-
plate does not certify that the paper
has been accepted for publication in the
named journal. INFORMS journal tem-
plates are for the exclusive purpose of
submitting to an INFORMS journal and
are not intended to be a true representa-
tion of the article’s final published form.
Use of this template to distribute papers
in print or online or to submit papers
to another non-INFORM publication is
prohibited.
Abstract.Warehouse optimization, particularly order fulfillment, has been studied
extensively, yielding a broad range of methods. Applying these to a specific warehouse
often remains largely manual, as suitable methods depend on the warehouse context
and must be combined across connected decision stages. Reusable implementations of
approaches for relevant subproblems also remain scarce. We present CASOP, an open-
source framework for context-aware pipeline synthesis. As part of the framework, we
develop a modular repository of reusable algorithms for item assignment, batching, rout-
ing, and scheduling. Under a common domain model and problem taxonomy CASOP
matches warehouse context against algorithm requirements to identify applicable con-
figurations and synthesizes them into executable pipelines of varying length. CASOP
is evaluated on seven instance sets comprising 24,704 instances across three problem
classes. The results demonstrate that context-specific pipeline synthesis reduces manual
pipeline modeling effort across heterogeneous warehouse settings while achieving
competitive solution quality, with mean gaps below 7% for every benchmark set against
best-known solutions from the literature, 98.4% of which are proven optimal. The
software is available at https://github.com/kit-dsm/ware_ops_pipes
andhttps://github.com/kit-dsm/ware_ops_algos.
Funding:This paper is part of the research project ”Data- and target-driven
sequential decision-making for time-dynamic logistics systems”, which was funded
by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) –
Grant ID 502552827.
Key words:Warehouse optimization, Software, Pipeline synthesis
1

---

# Page 2

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
2 Article submitted toINFORMS Journal on Computing
1. Introduction
Warehouse optimization has been studied extensively for more than five decades, resulting in a broad
range of models and algorithms (Boysen and de Koster 2025). In order fulfillment, these include
item assignment (IA), order batching (B), picker routing (R), and picker scheduling (S), which have
each been studied individually and in partially or fully integrated combinations, such as integrated
item assignment and routing (IAR) or batching and routing (BR) (de Koster et al. 2007, Gu et al.
2007, Boysen et al. 2019, Pardo et al. 2024, Bock et al. 2025).
Despite this extensive research history, reusable implementations of warehouse optimization
algorithms remain scarce. Public benchmark instances and selected reference implementations have
improved reproducibility for individual problems (Cambazard et al. 2019, Heßler and Irnich 2024),
but we are not aware of an open repository that provides modular implementations across multiple
order fulfillment problems under a common data model. This contrasts with adjacent fields, where
reusable software has become an important basis for algorithm development for both researchers
and domain experts. For example, in vehicle routing, HGS-CVRP is an open-source state-of-the-art
solver for the CVRP (Vidal 2022). PyVRP extends HGS-CVRP to an extensible Python package for
high-performance vehicle routing (Wouda et al. 2024). RoutingBlocks similarly provides modular
algorithmic building blocks for electric vehicle-routing problems (Klein and Schiffer 2024).
Several challenges hinder the development of reusable optimization software for order fulfillment.
First, order fulfillment comprises multiple connected decision problems that may be solved
sequentially or partially integrated. A routing algorithm may consume batches generated by a
preceding batching stage, whereas an integrated batching-and-routing approach directly consumes
customer orders. A reusable framework must therefore represent the data exchanged between decision
stages and remain extensible to additional subproblems and solution structures. Second, warehouse
settings differ in their layouts, resources, storage policies, order information, and available data. A
reusable representation must capture the warehouse context while allowing additional characteristics
and data to be incorporated. Third, the applicability of algorithms depends on this context. For
example, the single-picker routing algorithm of Ratliff and Rosenthal (1983) exploits the structure
of single-block, parallel-aisle layouts, while item-assignment approaches are only required if the
warehouse follows a scattered storage policy, i.e., the same items are stored at different locations.
Existing research addresses individual aspects of these challenges. Taxonomies structure variants
and subproblems of warehouse optimization (Pardo et al. 2024). Multiple studies evaluate algorithm
combinations for predefined settings (Petersen and Schmenner 1999, van Gils et al. 2019, Bahc ¸eci

---

# Page 3

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
Article submitted toINFORMS Journal on Computing3
and ¨Oncan 2022, Heßler and Irnich 2024), while recent branch-price-and-cut approaches provide
strong exact methods for order batching in single- and multi-block parallel-aisle warehouses (Wahlen
and Gschwind 2023, Wahlen 2026). Algorithm selection provides methods for choosing among
alternative solvers for a given problem instance (Xu et al. 2008, Bischl et al. 2016). Semantic modeling
provides means to describe domain knowledge and make assumptions explicit (Negri et al. 2017,
Knoll et al. 2019). Type-based synthesis approaches, such as the Combinatory Logic Synthesizer,
show how repositories of typed components can be used to generate valid compositions, for example,
for scheduling heuristics (M¨ackel et al. 2021). CLS-Luigi extends this idea to the generation of
executable data pipelines from algorithm repositories (Meyer et al. 2025). However, none of the
existing frameworks links warehouse context, algorithm requirements, pipeline construction, and
performance evaluation across multiple order fulfillment problems in a single software framework.
Consequently, selecting and connecting appropriate solution methods for a given warehouse setting
has largely remained an expert-driven manual design process (see left panel of Figure 1).
1 IA B R
2 IA BR
3 IA BR
4 IA B R
Algorithm
Repository
IA B R
BR S
Layout / Storage Policy ResourcesOrders
B
B
R
R
S
Layout / Storage Policy
IAR
IA B R
IA B R
IA BR S
</>
Manual modeling CASOP
Orders Resources
IA
Warehouse 
Context
IA B R
IAR
IA B R
B
IA B R
</>
IA
S
S
Figure 1 From manual pipeline design to context-aware synthesis of warehouse optimization pipelines with
CASOP.
In this work, we propose theContext-Aware Synthesis of Optimization Pipelines (CASOP)
framework that replaces this manual process with an automated and standardized process of mapping
algorithmic approaches, synthesizing algorithm pipelines, and systematic pipeline evaluation (see
right panel of Figure 1). Starting from a description of the warehouse context, CASOP identifies
applicable algorithm configurations and composes them into valid executable pipelines. A modular,
semantically annotated algorithm repository, taxonomy, and pipeline template provide the basis for
extending the framework with additional algorithms, subproblems, and solution structures and for
reusing common approaches across several problems.
More specifically, CASOP comprises the following features: (1)A modular algorithm repository:
Reusable algorithm implementations for key order fulfillment subproblems provided through

---

# Page 4

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
4 Article submitted toINFORMS Journal on Computing
harmonized interfaces. (2)Semantic representation of warehouse context and algorithm
requirements: A machine-readable description of warehouse system characteristics in the form of a
data card, covering layout, articles, orders, resources, and storage; a machine-readable description
of algorithm requirements in the form of an algorithm card. (3)Problem taxonomy and pipeline
template: An extendable taxonomy decomposing order fulfillment problems into subproblems and
a corresponding pipeline template, currently covering three problem classes. (4)Context-specific
algorithm applicability: Matching of warehouse features to algorithm requirements to identify the
applicable algorithms for each subproblem. (5)Automated pipeline synthesis: Generation of all
valid pipelines from the space of applicable algorithms through combinatory logic synthesis and
runtime-efficient execution of all pipelines to identify the best-performing pipeline.
While the framework is designed to be extensible beyond the problem classes considered here, this
work focuses on order fulfillment problems in warehouse optimization. Namely, we apply CASOP
to seven instance sets covering three problem classes: the single-picker routing problem with and
without scattered storage (SPRP, SPRP-SS), order batching and picker routing problem (OBRP), and
the order batching, picker routing, and scheduling problem (OBRSP). To the best of our knowledge,
these problems and the corresponding subproblems have not been studied jointly in the literature.
The remainder of this paper is organized as follows. Section 2 reviews related work on reusable
optimization software and data models, context modeling, and pipeline synthesis. Section 3 introduces
the operational decision problems considered. Section 4 presents the CASOP framework. Section 5
reports on the experimental validation of the framework, followed by a conclusion in Section 6.
2. Related Work
In this section, we review work related to ours in three areas: reusable software and data models for
warehouse optimization, semantic information modeling, and automated pipeline synthesis.
2.1. Reusable Software and Data Models for Warehouse Optimization
Reusable optimization software has improved the accessibility and extensibility of solution methods
in adjacent domains. PyVRP provides a reusable implementation of hybrid genetic search for
vehicle-routing problems (Wouda et al. 2024), while RoutingBlocks provides modular components
and common representations for developing vehicle-routing algorithms (Klein and Schiffer 2024).
For warehouse optimization, to the best of our knowledge, no unified algorithm library exists that
covers multiple problems. Instead, researchers often provide instance sets in varying formats.
In particular, Heßler and Irnich (2024) made a significant contribution to standardizing instance
representations by converting instances from multiple previous works into a unified format, covering

---

# Page 5

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
Article submitted toINFORMS Journal on Computing5
instances for both the single-picker routing and the order batching and picker routing problem.
Although this is a very valuable contribution, the instance format of Heßler and Irnich (2024)
encodes several fixed assumptions that constrain both its expressiveness and its adaptability to new
problem settings. For example, a single depot location is assumed, and, besides a generic pick
capacity, no information about picker resources is modeled, such as travel or picking speed. Further,
the warehouse layout is given in a parameterized fashion, in terms of the number of aisles, number
of pick locations, and fixed distances between them.
2.2. Context Modeling
Semantic information models, commonly represented through formal ontologies, have been proposed
across various domains to standardize knowledge representation and support decision processes.
In algorithm selection, Kostovska et al. (2021) propose the OPTION ontology for semantically
representing optimization algorithms, benchmark problems, and evaluation measures, but not for
reasoning about algorithm applicability or composing executable solution pipelines.
In intralogistics, Negri et al. (2017) comprehensively review existing ontology frameworks
and extend the Manufacturing Systems Ontology with entities for internal logistics, including
transporters, operators, and storage functions. Knoll et al. (2019) relate logistical process activity
and information flow, while Klein et al. (2021) propose an ontology for autonomous warehouses.
Although such ontologies are valuable for structuring semantic information, Knoll et al. (2019)
identify inconsistent terminology and levels of detail across warehousing ontologies, indicating
limited standardization.
In machine learning, Pushkarna et al. (2022) propose data cards to document increasingly complex
multimodal datasets and standardize their use and intent. Mitchell et al. (2019) similarly propose
model cards describing trained models, including their architecture, training data, and intended tasks.
Yang et al. (2025) use model cards to select trained classification models according to a specified
task. The approach is also used on platforms such as Hugging Face, where open-source models
and datasets are shared. For warehouse optimization, however, a lightweight representation linking
warehouse characteristics with algorithm requirements is still missing.
2.3. CLS and Data Pipeline Synthesis
Software product-line engineering studies how families of related software variants can be derived
from shared reusable assets rather than implemented independently (Clements and Northrop 2001).
Within this broader context, the Combinatory Logic Synthesizer (CLS) automatically composes

---

# Page 6

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
6 Article submitted toINFORMS Journal on Computing
valid variants from repositories of typed components (Bessai et al. 2014). Component types encode
both programmatic interfaces and semantic properties describing their domain-specific role. Given a
component repository and a target specification, CLS solves the inhabitation problem by enumerating
all valid compositions satisfying it (Bessai et al. 2014).
CLS has been applied to structural variants of discrete-event simulation models for material flow
systems (Mages et al. 2022, Winkels et al. 2024). M¨ackel et al. (2021) build a CLS repository of
heuristics and dispatching rules for scheduling problems, from which CLS composes algorithms
whose intersection types match the problem class. This maps problem characteristics to applicable
algorithms but does not capture requirements beyond the machine environment, such as instance-
specific feature conditions or data-dependent compatibility constraints. Across these applications,
semantic types encode component applicability and CLS exhaustively enumerates valid compositions,
a pattern transferable to warehouse pipelines combining, e.g., batching, routing, and scheduling.
CLS-Luigi combines CLS with Luigi, a workflow management system for dependency-based
pipelines, to automate the generation and execution of analytics pipelines from an algorithm
repository (Meyer et al. 2025). It supports varying pipeline structures, reuses cached intermediate
results, and can combine algorithms from different domains, e.g., data preprocessing, machine
learning, and decision making. To the best of our knowledge, these synthesis approaches have not
been applied to warehouse optimization pipelines spanning multiple order-fulfillment problems.
3. Domain Model and Optimization Components
Figure 2 illustrates how the subproblems of order fulfillment might be connected. Depending on
the warehouse context, the problem space may be smaller or larger, and subproblems such as order
batching and picker routing could also be solved in an integrated fashion. In this section, we present
a domain model that structures the data relevant for the order fulfillment subproblems, describe the
subproblems and optimization objectives, and present an algorithm repository for each subproblem.
Order BatchingOrders Item Assignment Routing
 Scheduling
t
Figure 2 Decomposition of order fulfillment into related decision problems.

---

# Page 7

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
Article submitted toINFORMS Journal on Computing7
Table 1 Summary of domain-model notation.
Domain Symbol Description
ArticlesDomainA, 𝑎∈ ASet of articles and an article𝑎
𝑤(𝑎), 𝑣(𝑎) ∈R >0 Weight and volume of article𝑎
OrdersDomainO, 𝑜∈ OSet of customer orders and an order𝑜
L (𝑜), ℓ∈ L (𝑜)Set of order lines of order𝑜and an order lineℓ
𝑎(ℓ) ∈ A, 𝑞(ℓ) ∈NArticle and quantity requested by order lineℓ
𝑡arr (𝑜), 𝑡 due (𝑜) ∈R ≥0 Arrival time and due date of order𝑜
ResourcesDomainR, 𝑟∈ RSet of resources and a resource𝑟
𝑠(𝑟), 𝜏(𝑟) ∈R >0 Travel speed and handling time per pick of resource𝑟
𝐾∈N, 𝑘∈ {1, . . . , 𝐾}Number and index of capacity dimensions
δ=(𝛿 1, . . . , 𝛿𝐾 )Load measures of the capacity dimensions (e.g., items, order
lines, orders, weight, or volume)
𝑐𝑘 (𝑟) ∈R >0, 𝑛 box(𝑟) ∈N Per-box capacity limit in dimension 𝑘 and number of boxes for
resource𝑟
StorageDomainS, 𝑠∈ SSet of storage locations and a storage location𝑠
inv :A × S →Z ≥0,inv(𝑎, 𝑠) Inventory-state function and inventory of article 𝑎 at location 𝑠
LayoutDomain𝑛 𝑎, 𝑛𝑏, 𝑛𝑝 ∈NNumbers of aisles, blocks, and pick locations per aisle
𝑑 𝑝, 𝑑𝑎 ∈R >0 Distances between adjacent pick locations and aisles
𝑝𝑠, 𝑝𝑒 ∈𝑉Start and end (depot) positions
𝐺=(𝑉, 𝐸), 𝐸⊆𝑉×𝑉Warehouse layout graph with vertices𝑉and feasible
connections𝐸
𝑑:𝑉×𝑉→R ≥0,pred :𝑉×𝑉→𝑉Shortest-path distance and predecessor function for path
reconstruction
3.1. Domain Model
The order fulfillment process takes place within a warehouse system composed of storage locations
connected by travel aisles. To encapsulate the data relevant to solving decision problems in order
fulfillment, we represent it using five domain objects: LayoutDomain, ArticlesDomain,
OrdersDomain, ResourcesDomain, andStorageDomain. Each domain object is annotated
with a categorical type that captures the structural characteristics of the warehouse setting relevant
to algorithm applicability. The domain-model notation used below is summarized in Table 1. The
domain objects and domain models are implemented as Python dataclass objects and are
extendable based on the requirements of algorithms. The following description is limited to the
domain information and notation required for the subsequent method and computational study.
ArticlesDomain Let A be the set containing all articles present in the warehouse. Each article
𝑎∈ A can additionally be characterized by basic physical properties such as its weight 𝑤(𝑎) ∈R >0
and volume𝑣(𝑎) ∈R >0, which define space and capacity requirements for batching.
OrdersDomain Let O denote the set of customer orders. Each order 𝑜∈ O consists of a set of
order lines L (𝑜). Each order line ℓ∈ L (𝑜) requests a specific article 𝑎(ℓ) ∈ A in a given quantity
𝑞(ℓ) ∈N . Orders may further include temporal attributes, including an arrival time 𝑡arr (𝑜) ∈R ≥0
and a due date 𝑡due(𝑜) ∈R ≥0. These attributes support time-dependent decision rules and objectives.

---

# Page 8

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
8 Article submitted toINFORMS Journal on Computing
ResourcesDomain Fulfillment operations are performed by a set of resources R, such as
human pickers or autonomous mobile robots. Each resource 𝑟∈ R can be specified by its travel
speed 𝑠(𝑟) ∈R >0 and handling time per pick 𝜏(𝑟) ∈R >0. Resources may have a load capacity
modeled through an associated pick cart. The cart capacity is represented by 𝐾 capacity dimensions
δ=(𝛿 1, . . . , 𝛿𝐾), where 𝛿𝑘 specifies how load is measured in dimension 𝑘, e.g., by number of
items, order lines, orders, weight, or volume. For each resource 𝑟∈ R and capacity dimension
𝑘∈ {1, . . . , 𝐾} , 𝑐𝑘 (𝑟) ∈R >0 denotes the maximum load of one box in dimension 𝑘. Here, a box
represents a load compartment of the pick cart. The cart further specifies the number of available
boxes 𝑛box(𝑟) and whether a box may contain items from multiple orders; carts with a single
compartment are represented by𝑛 box(𝑟)=1.
StorageDomain Articles are stored at physical locations S, governed by a storage policy. Each
location 𝑠∈ S is characterized by coordinates (𝑥, 𝑦) in the warehouse layout and may hold a quantity
of one or more articles. The inventory state at a given point in time is represented by the function
inv :A × S →Z ≥0, where inv(𝑎, 𝑠) denotes the inventory level of article𝑎 at storage location 𝑠. The
domain type distinguishes between dedicated storage, where each article is assigned to exactly one
location, and scattered storage, where articles may be stored at multiple locations.
LayoutDomain The spatial structure of the warehouse can be described in two complementary
forms. First, a parametric description captures the regular structure of conventional parallel-aisle
warehouses through the number of aisles 𝑛𝑎, blocks 𝑛𝑏, pick locations per aisle 𝑛𝑝, and distances
between them (𝑑 𝑝, 𝑑𝑎), along with start and end positions 𝑝𝑠 and 𝑝𝑒. Second, an explicit spatial
representation describes the warehouse as a layout graph 𝐺=(𝑉, 𝐸) , where 𝑉 denotes pick nodes
and depots, 𝐸⊆𝑉×𝑉 the feasible connections, and 𝑑:𝑉×𝑉→R ≥0 assigns shortest-path distances.
A predecessor function pred :𝑉×𝑉→𝑉 supports path reconstruction to obtain the actual pick route.
The domain type distinguishes conventional parallel-aisle layouts from unconventional designs such
as fishbone or flying-V (Boysen et al. 2019).
3.2. Subproblems of Order Fulfillment
We decompose order fulfillment into four subproblems: item assignment, order batching, picker
routing, and picker scheduling. We describe each of these subproblems in detail below.
Item AssignmentIn warehouses with scattered storage policies, where articles may be stored at
multiple locations simultaneously, the item assignment problem determines from which specific
storage location(s) each requested article should be picked. This stage resolves each order line
ℓ∈ L (𝑜) to one or more storage locations 𝑠∈ S based on the inventory function inv(𝑎, 𝑠) , such that

---

# Page 9

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
Article submitted toINFORMS Journal on Computing9
the requested quantity 𝑞(ℓ) can be fulfilled. When a single location has insufficient inventory, the
quantity may be split across multiple locations. The output is a set of resolved pick positions, each
specifying a pick node, the quantity to retrieve, and its associated order line.
Order BatchingTo reduce travel time, multiple customer orders can be combined into batches
that are retrieved in a single picker tour. The batching problem groups orders 𝑜∈ O into batches
𝑏∈ B , subject to the capacity constraints of the pick cart, including its per-box capacity limits𝑐𝑘 (𝑟) ,
number of boxes 𝑛box(𝑟) , and whether a box may contain items from multiple orders. Each batch
forms a pick list containing all order lines from its constituent orders.
Picker RoutingFor each pick list, the routing problem determines the sequence in which pick
locations are visited and the path through the warehouse. For each batch 𝑏∈ B , the output is a pick
tour 𝜎𝑏 specifying the visited locations, their sequence, and the corresponding path through the
layout graph𝐺=(𝑉, 𝐸). Its total travel distance is denoted by𝑑(𝜎 𝑏).
SchedulingPicker scheduling determines when each pick list or tour is executed and which resource
handles it. In a multi-picker system, scheduling comprises both sequencing and resource assignment.
Sequencing determines the execution order of tours, while assignment allocates tours to available
resources. In a single-picker system, scheduling reduces to sequencing. The output is a schedule
consisting of an assignment function 𝜌:B → R , an execution sequence, and start and completion
times 𝑡start(𝑏) and 𝑡comp(𝑏) for every batch 𝑏∈ B . A batch cannot start before all constituent orders
have arrived, i.e., 𝑡start(𝑏) ≥max 𝑜∈𝑏 𝑡arr (𝑜) . The completion time 𝑡comp(𝑏) is determined by 𝑡start(𝑏) ,
the tour distance 𝑑(𝜎 𝑏), and the travel speed 𝑠(𝜌(𝑏)) and handling time 𝜏(𝜌(𝑏)) of the assigned
resource. For𝑜∈𝑏, the resulting order completion time is𝑡 comp(𝑜)=𝑡 comp(𝑏).
3.3. Optimization Objectives
The overall optimization objective in the order fulfillment context depends on operational priorities
and available data. Common objectives in order fulfillment include:
•Total travel distance:Sum of the distances of all pick tours, Í
𝑏∈B 𝑑(𝜎 𝑏).
•Total picking time:Sum of the execution times of all pick tours, Í
𝑏∈B
𝑡comp(𝑏) −𝑡 start(𝑏).
• Makespan:Time from the start of the first pick tour until completion of the last,
max𝑏∈B 𝑡comp(𝑏) −min 𝑏∈B 𝑡start(𝑏).
•On-time rate:Percentage of orders completed by their due date,
100|{𝑜∈ O |𝑡 comp(𝑜) ≤𝑡 due(𝑜)}|/|O|.

---

# Page 10

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
10 Article submitted toINFORMS Journal on Computing
3.4. Algorithm Repository and Configuration Space
For each subproblem, there are multiple optimization algorithms. However, we are not aware of
an open-source repository providing reusable implementations across the described warehouse
optimization subproblems under a common data model.
Algorithm RepositoryWe provide the open-source ware ops algos repository, containing
modular implementations for item assignment, batching, routing, and scheduling. We focus on
highlighting the key concepts in the following and refer to the repository athttps://github.c
om/kit-dsm/ware_ops_algosand the Online Supplement for more detail.
The repository currently includes 20 implemented approaches: five for item assignment, four
for batching, eight standalone routing approaches, one integrated item-assignment-and-routing
approach, one integrated batching-and-routing approach, and one scheduling approach. These include
constructive heuristics, metaheuristics, and exact methods drawn from established approaches in
the literature. All implementations follow a common software and data model. They implement a
shared Algorithm base class parameterized by input and output types, operate on the domain
objects introduced in Section 3.1, and return typed SolutionObjects containing the algorithm
outputs that can be consumed by subsequent algorithms through a commonsolvemethod.
Tables S1, S2, S4, and S5 of the Online Supplement summarize the implemented approaches for
item assignment, batching, routing and integrated approaches, and scheduling, respectively. The corre-
sponding appendix sections describe the individual approaches, their variants and parameterizations,
and the underlying literature in more detail.
Configuration SpaceSeveral approaches in the repository admit multiple configurations, either
through algorithm-specific options or by composition with other algorithms. For example,
PriorityBatching and ListScheduling are specialized by alternative sorting and dis-
patching rules, respectively, while ClarkAndWrightBatching requires a routing evaluator,
LocalSearchBatching additionally requires a constructive batching approach for its initial
solution, and SeedBatching is configured by a seed criterion and a similarity measure. Each com-
patible routing evaluator, initializer–routing combination, or seed-criterion–similarity combination
therefore defines a different fully specified variant.
We refer to each directly executable implementation or fully specified variant as an executable
algorithm configuration. The applicability of these configurations depends on the warehouse context
and available data, while their valid composition depends on the problem structure. CASOP
addresses both aspects by identifying the applicable configurations for a given warehouse setting
and composing them into valid optimization pipelines.

---

# Page 11

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
Article submitted toINFORMS Journal on Computing11
4. CASOP
We present the framework coinedContext-Aware Synthesis of Optimization Pipelines(CASOP) that
enables the automated mapping of warehouse characteristics to compatible algorithmic approaches,
the synthesis of valid algorithm pipelines, and their systematic evaluation. The corresponding
pipeline synthesis and evaluation software is provided in the open-source ware ops pipes
repository. The CASOP framework consists of five building blocks, which are illustrated in Figure 3
and discussed in detail in the following subsections: (1) data cards and domain objects describe the
warehouse setting; (2) algorithm cards describe algorithm requirements; (3) the taxonomy defines
the considered problem structures; (4) the pipeline synthesizer identifies applicable algorithms and
composes valid pipelines; and (5) the pipeline evaluator ranks the executed pipelines.
OrdersDomain
Context-aware
Pipeline Synthesizer
Pipeline 
Evaluator
Algorithm Repository
Requirements
Algorithm Cards
Subproblem Objective
Features
Data Card
Problem Objective
Domain-Algorithm
Mapper
Algorithm Card
Algorithm
CardsAlgorithm
Cards
Algorithm
Card
Data 
Card
Problem
Taxonomy
Subproblems
Taxonomy
1
3
2
4 5
Algorithm Card
LayoutDomain
 Resources
Domain
StorageDomain
ArticlesDomain
Objective
RB
B
B
R
R
S
RoutingBatching Scheduling …
S
BB BR
Figure 3 Core building blocks of the CASOP framework.
4.1. Data Cards and Domain Objects
A data card I describes a warehouse setting. It is defined by I=⟨𝑃, 𝑍,D 1, . . . ,D5⟩, where 𝑃
denotes the problem class, 𝑍 the objective, and D1, . . . ,D5 are the five data domains introduced in
Section 3.1. Each domain object D𝑖 =⟨𝑇 𝑖, 𝐹𝑖⟩ expresses the categorical type 𝑇𝑖 (e.g., conventional
for layout or scattered for storage), and features𝐹𝑖 of the corresponding domain models.
Data cards are structured hierarchically in YAML, mirror the domain composition, and can be
extended as the domain model grows. Features are listed by name and an optional value. When
a feature carries a concrete value (e.g., n blocks: 2 ), this value can be used for constraint

---

# Page 12

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
12 Article submitted toINFORMS Journal on Computing
name: HennWaescher
problem_class: OBRP
objective: distance
layout:
type: conventional
objects:
- name: LayoutParams
features:
- name: n_blocks
value: 1
articles:
type: standard
orders:
type: standard
resources:
type: human
objects:
- name: PickCart
features:
- name: dimensions_type
value: [items]
- name: n_boxes
value: 1
storage:
type: dedicated
(a)HennWaescher.
name: foodmart
problem_class: OBRP
objective: distance
layout:
type: conventional
objects:
- name: LayoutParams
features:
- name: n_blocks
value: 2
articles:
type: standard
orders:
type: standard
resources:
type: human
objects:
- name: PickCart
features:
- name: dimensions_type
value: [items]
- name: n_boxes
value: 8
storage:
type: dedicated
(b)Foodmart.
Figure 4 Selected fields from theHennWaescherandFoodmartdata cards, illustrating different warehouse
settings.
evaluation, while features without an explicit value signal availability. Figure 4 illustrates how data
cards represent different warehouse contexts for the same problem class usingHennWaescher(Henn
et al. 2010) andFoodmart(Valle et al. 2017, van Gils et al. 2019). We constrain the example to
features highlighting contextual differences; the full cards are available in the repository.
4.2. Algorithm Cards
Each algorithm in the algorithm repository is accompanied by an algorithm card. An algorithm card
𝛼∈A is represented by 𝛼=⟨𝑅 𝛼, 𝑃𝛼, 𝑍𝛼⟩, where 𝑅𝛼 collects the domain-specific requirements for
each referenced domain D𝑖, denoted by 𝑅𝛼,𝑖, 𝑃𝛼 denotes the subproblem addressed, and 𝑍𝛼 the
optimization objective declared by the algorithm card (empty for constructive methods without an
explicit objective). Each requirement 𝑅𝛼,𝑖 is specified by 𝑅𝛼,𝑖 =⟨𝑇 𝛼,𝑖, 𝐹𝛼,𝑖, 𝐶𝛼,𝑖⟩, where 𝑇𝛼,𝑖 denotes
the required domain types, 𝐹𝛼,𝑖 the required features, and 𝐶𝛼,𝑖 the feature constraints. Constraints
can include comparison and set relations over features such as equals, greater than, or in,
as well as logical combinations using and and or. This allows modeling requirements that go
beyond feature presence. For example, the Ratliff–Rosenthal routing algorithm requiresn blocks
to equal one, whereas the TSP-based routing algorithm does not impose this restriction.

---

# Page 13

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
Article submitted toINFORMS Journal on Computing13
algo_name: LSBatching
problem_type: batching
objective: Distance
requirements:
resources:
type: [any]
features: [capacities,
dimensions_type]
orders:
type: [any]
features: [order_id]
configuration:
routing_class:
problem_type: routing
start_batching_class:
problem_type: batching
(a) Base algorithm card.
base: LSBatching
configuration:
routing_class:
SShape
start_batching_class:
DueDate
(b) Example configuration.
algo_name:
LSBatchingSShapeDueDate
problem_type: batching
objective: Distance
requirements:
layout:
type: [conventional]
features: [start_node,
distance_matrix]
resources:
type: [human]
features: [capacities,
dimensions_type]
orders:
type: [any]
features: [order_id, due_date]
(c) Resolved algorithm card.
Figure 5 Configuration and resolution of theLSBatchingalgorithm card.
Algorithm requirements, subproblem, objective, and optional configuration options are specified
in YAML-formatted algorithm cards. This representation can be extended with additional features,
constraints, and domain objects as the domain model evolves.
Some batching methods, such as local search (LS), seed-based batching, and savings-based
batching, expose configuration options that either reference another algorithm card for a specified
subproblem or select from predefined values. For example, the base LSBatching algorithm
card defines two configuration options: a routing algorithm for distance evaluation and a batching
algorithm for its initial solution. Figure 5 illustrates this case for SShape and DueDate. Only
fields relevant to configuration resolution are shown; the full cards are available in the repository.
By contrast, SeedBatching selects a seed criterion and similarity measure from values defined
directly in its algorithm card. Resolving a configuration combines the requirements of the base
algorithm with those introduced by the selected algorithms or values, yielding the executable
algorithm configuration.
4.3. Taxonomy
The problem taxonomy 𝑇𝑃 formalizes the mapping from each problem class 𝑃 to its constituent
subproblems. The taxonomy is given in Figure 6. It is based on the classification of order batching
problems recently proposed by Pardo et al. (2024). To allow a broader range of problems to be
covered, we extend it by the picker routing problem (PRP) and the IA subproblem, which are not
covered in their work. The mapping can be extended with further problem classes and subproblems
as the scope of the framework grows.
In our taxonomy, the PRP comprises item assignment and routing, which may be solved sequentially
or jointly through an integrated item-assignment-and-routing approach. The order batching and

---

# Page 14

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
14 Article submitted toINFORMS Journal on Computing
picker routing problem (OBRP) combines item assignment, order batching, and picker routing, with
the option to solve batching and routing jointly through an integrated formulation. The OBRSP
additionally includes scheduling.
P
PRP OBRP OBRSP
IA
R
IAR IA
B
R
BR
IA
B
R
S
BR
S
Figure 6 Problem taxonomy implemented in CASOP.
4.4. Pipeline Synthesizer
The pipeline synthesizer uses the data card I, algorithm cards A, and taxonomy 𝑇𝑃 to identify
applicable algorithm configurations, compose them into valid pipelines, and execute them.
4.4.1. Domain-Algorithm MappingCASOP includes a mapping mechanism that determines
which algorithms from the repository A are applicable to a given data card I. The mapping
generates the subset A∗ ⊆A of applicable algorithm configurations and is implemented by the
DomainAlgoMapper class, which takes A, I, and 𝑇𝑃 as input and returns A∗. It proceeds in the
following two stages.
(1) Problem-type filteringAn algorithm described by algorithm card 𝛼=⟨𝑅 𝛼, 𝑃𝛼, 𝑍𝛼⟩ passes
the first stage if its declared subproblem 𝑃𝛼 corresponds to the problem class 𝑃 declared in I, or to
one of its subproblems as defined by the taxonomy𝑇𝑃 (see Section 4.3). For example, if I declares
𝑃=OBRP , then algorithms for the subproblems IA, B, R, and BR are admitted, while scheduling
algorithms are filtered out.
(2) Requirement matchingEach remaining configuration is checked against the domain objects
D1, . . . ,D5 of I. Specifically, for each domainD𝑖 =⟨𝑇 𝑖, 𝐹𝑖⟩ with requirements𝑅𝛼,𝑖 =⟨𝑇 𝛼,𝑖, 𝐹𝛼,𝑖, 𝐶𝛼,𝑖⟩,
the framework verifies:
(a) Type compatibility: The required domain type matches the data card’s type, i.e., 𝑇𝑖 ∈𝑇 𝛼,𝑖,
whereanyindicates no restriction.
(b) Feature availability: All required features are present, i.e.,𝐹 𝛼,𝑖 ⊆𝐹 𝑖.

---

# Page 15

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
Article submitted toINFORMS Journal on Computing15
(c) Constraint satisfaction: All feature constraints𝐶 𝛼,𝑖 are satisfied by the feature values inI.
An algorithm𝛼is applicable if and only if conditions (a)-(c) hold for every referenced domain.
4.4.2. Context-Aware PipelinesThe synthesizer builds and executes valid algorithm pipelines
for the active problem class. It uses CLS-Luigi, which combines CLS with Luigi. CLS takes a
repository of typed components and a target component, and searches for component combinations
that can produce this target. Luigi executes the resulting combinations as directed acyclic task
graphs and caches intermediate results. We implement the taxonomy from Figure 6 and the data
flow between subproblems as a CLS-Luigi pipeline template, shown in Figure 7.
Figure 7 Pipeline template implemented in CASOP. For readability, not all concrete components are shown.
First, the InstanceLoader provides the domain objects and instance data required by the
decision components. We separate the loading of the layout domain via the LayoutLoader
component which hashes the signature of the corresponding layout representation to allow for
caching. Further, problem-specific components model the data flow of the problems defined in the
taxonomy.AbstractItemAssignment produces resolved pick positions. Standalone routing
consumes a BatchingSolution. MultiOrderBatching obtains this solution by applying a
batching algorithm from the repository. SingleOrderBatching is a fixed template component
that places each order in a separate batch. AbstractPickerRouting has three alternatives:
PickerRouting, which depends on a BatchingSolution; CombinedBR, which depends
directly on item assignment and jointly performs batching and routing; and CombinedIAR, which
depends directly on the InstanceLoader and jointly performs item assignment and routing.
Finally, AbstractScheduling consumes routing solutions and instance data. It assigns tours
to resources and determines their execution sequence.
ResultAggregation is the terminal synthesis target and collects performance metrics,
runtimes, and algorithm configurations used in each pipeline. Abstract components define the

---

# Page 16

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
16 Article submitted toINFORMS Journal on Computing
InstanceLoader ResultAggregationDistanceGIA RRDueDate
IA-B-R
IA-BR
InstanceLoader ResultAggregationDistanceGIA CBR
Figure 8 Example pipelines resulting from the defined template for the same problem (OBRP).
decision subproblems and their typed inputs and outputs, while concrete algorithm implementations
instantiate them. Before synthesis, CASOP restricts the concrete algorithm components to the
algorithms returned by DomainAlgoMapper, such that only algorithms that match the data card,
problem class, and feature constraints are available to CLS-Luigi.
Starting from ResultAggregation, CLS searches for all valid component combinations
that can produce the requested result object. In our implementation, ResultAggregation
is specialized into objective-specific targets, ResultAggregationDistance and
ResultAggregationDueDate. Each valid inhabitant corresponds to one executable pipeline.
The number of synthesized pipelines depends on the number of applicable algorithm configurations
per subproblem and on the structural alternatives encoded in the template.
Figure 8 shows two pipelines synthesized for OBRP: a sequential item-assignment–batching–
routing pipeline and an integrated batching-and-routing alternative that bypasses the separate
batching and routing stages. Both begin with greedy item assignment (GIA). The sequential pipeline
then applies due-date batching and Ratliff–Rosenthal routing (RR), whereas the alternative uses
combined batching and routing (CBR) to solve the latter two stages jointly.
4.5. Pipeline Evaluator
Based on the aggregated results, we identify the best-performing pipeline with respect to the objective
𝑍 specified in the data card I. To this end, PipelineEvaluator ranks all successfully solved
pipelines by objective value.
5. Computational Results
In this section, we evaluate CASOP along three dimensions: the context-specific pipeline space,
solution quality compared with best known solutions from the literature, and the performance loss
from using one fixed pipeline instead of the best pipeline for each instance.

---

# Page 17

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
Article submitted toINFORMS Journal on Computing17
Table 2 Overview of instance sets used in the computational study.
Layout Capacity Storage Orders Resources
Problem Instance set # inst.𝑛𝑏 𝑛𝑎 𝑛𝑝 𝛿1 𝑐1(𝑟)𝑛 box(𝑟)Type # pol.|O| |L (𝑜)| |R |
PRP SPRP2,400 1 5–50 30–180 — — — Dedicated 1 1 3–30 1
SPRP-SS14,300 1 5–50 30–180 — — — Scattered 1 1 3–30 1
OBRP
BahceciOencan1,350 1 10 10 Items 5–30 1 Dedicated 5 8–12 1–4 1
HennWaescher5,760 1 10 45 Items 30–75 1 Dedicated 2 20–100 4–24 1
MuterOencan270 1 10 10 Items 24–48 1 Dedicated 1 20–100 2–10 1
Foodmart144 2 8 33 Items 40 8 Dedicated 1 5–2000 1–23 1
OBRSPKris480 2 6–18 60–180 Order lines 4–45 1 Dedicated 1 6–300 1–45 2–6
5.1. Experiment Setup
Instance sets and algorithmsThe study draws on established instance sets from the warehouse-
optimization literature that have been used to evaluate recent exact and high-performance methods
(Briant et al. 2023, Wahlen and Gschwind 2023, Heßler and Irnich 2024, Wahlen 2026). Together,
the sets cover PRP, OBRP, and OBRSP and differ substantially in layout, storage policy, capacity
representation, order size and volume, and the number of available resources. This range also includes
settings grounded in operational data:Foodmartis partially based on real-world online-grocery data,
whileKrisoriginates from a real-life spare-parts warehouse (Valle et al. 2017, van Gils et al. 2019).
Table 2 summarizes the seven benchmark sets used in the computational study. Using the notation
introduced in Section 3.1, the “Layout” columns report the number of blocks 𝑛𝑏, aisles 𝑛𝑎, and
pick locations per aisle 𝑛𝑝. The “Capacity” columns report the load measure 𝛿1, the corresponding
per-box capacity limit 𝑐1(𝑟) , and the number of boxes 𝑛box(𝑟) . All benchmark sets considered here
use a single capacity dimension ( 𝐾=1 ). For Foodmart, the pick cart consists of eight separate
boxes with a capacity of 40 items each, and different orders may not share a box. For the other
capacity-constrained instance sets, the pick cart is represented by a single shared load compartment.
“Storage Type” denotes the storage policy, while “# Pol.” gives the number of storage-policy variants.
The “Orders” columns report the number of orders |O| and order lines per order |L (𝑜)| , and |R |
denotes the number of picker resources.
The computational study uses the algorithm implementations marked with * in Tables S1, S2, S4,
and S5 of the Online Supplement. The two standalone TSP formulations are excluded because, for the
single-block layouts considered here, exact routing is already provided more efficiently by the Ratliff–
Rosenthal (RR) dynamic program. Although applicable to theBahceciOencan,HennWaescher,

---

# Page 18

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
18 Article submitted toINFORMS Journal on Computing
andMuterOencansettings, our CBR implementation is evaluated only onBahceciOencan, the
smallest OBRP instance set with between 8 and 12 orders. Its model size grows quadratically with
the number of pick positions and linearly with the number of candidate batches, making model
construction impractical for the larger sets. CBR therefore mainly serves to demonstrate integrated
batching-and-routing pipelines in CASOP. Related approaches and literature are briefly discussed in
Section S1.3 of the Online Supplement. Configurable batching methods use the configurations as
specified in Table S6 of the Online Supplement.
Experiments ran on an Intel Xeon W5-2445 (10 cores, 125 GB RAM) with Python 3.13.7 and
Gurobi 12.0.3, with local search and CBR limited to 240 seconds.
Evaluation protocolFor each instance, the virtual best solver (VBS) is the best-performing CASOP
pipeline, with ties being resolved by shorter runtime. The single best solver (SBS) is the fixed
pipeline with the lowest mean regret across an instance set.
We first compare the VBS and the best known solutions (BKS) available from the literature. A
detailed description of the provenance of the BKS is given in Section S2 of the Online Supplement.
Let 𝑧VBS
𝑖 and 𝑧BKS
𝑖 denote their respective objective values for instance 𝑖. We report the relative gap
between VBS and BKS as 100(𝑧 VBS
𝑖 −𝑧 BKS
𝑖 )/𝑧 BKS
𝑖 .
We further compare the SBS and VBS to quantify how much performance is lost when one fixed
pipeline is used instead of selecting the best pipeline for each instance. For pipeline 𝜆, let 𝑧𝜆𝑖 denote
its objective value on instance 𝑖. For minimized objectives, regret is 𝑟𝜆𝑖 =100(𝑧 𝜆𝑖 −𝑧 VBS
𝑖 )/𝑧 VBS
𝑖 ,
while for on-time rate it is measured in percentage points (pp). While the VBS–BKS comparison is
naturally restricted to those instances for which BKS are available, the VBS–SBS comparison uses
the full space of instances evaluated through CASOP. We report mean, 90th-percentile (𝑝90), and
maximum SBS regret per instance set.
For PRP and OBRP, both comparisons use travel distance as the objective. For the OBRSP
instance setKris, the VBS–BKS comparison uses the original hard due-date constraint and compares
total picking time amongfeasible pipelines. The VBS–SBS analysis instead treats due dates as soft
and evaluates total picking time, makespan, and on-time rate to study the effect of the objective.
5.2. Resulting Pipeline Space
Table 3 reports the evaluated algorithm configurations and the resulting number of synthesized
pipelines for each instance set. The domain–algorithm mapping restricts the repository A to the
applicable configurations A∗ based on the data card I. The pipeline template then composes the
applicable configurations into valid pipelines for the problem class defined by𝑇𝑃.

---

# Page 19

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
Article submitted toINFORMS Journal on Computing19
Table 3 Resulting pipelines by instance set.
Evaluated components Pipelines
Instance set IA B R IAR BR S per instance
SPRP1 1 6 0 0 0 6
SPRP-SS5 1 6 1 0 0 31
BahceciOencan1 11 6 0 1 0 67
HennWaescher1 11 6 0 0 0 66
MuterOencan1 11 6 0 0 0 66
Foodmart1 9 5 0 0 0 45
Kris1 15 5 0 0 3 300
For instance sets where no partially or fully integrated solution approaches are available, the
number of pipelines is the Cartesian product of the available configurations. ForHennWaescherand
MuterOencan, this gives 1·11·6=66 IA–B–R pipelines.
The pipeline counts highlight how integrated approaches, e.g., integrated item assignment and
routing, and additional decision stages, such as scheduling in the OBRSP, lead to non-Cartesian
pipelines. In the case ofSPRP-SSandBahceciOencan, both integrated and partially integrated
approaches are available in the form of RR-NF and CBR. Thus, forSPRP-SS, 30 sequential IA–R
pipelines are complemented by one integrated IAR pipeline.BahceciOencancombines 66 IA–B–R
pipelines with one partially integrated IA–BR pipeline. ForKris, the applicable item-assignment,
batching, and routing configurations first yield1·15·5=75 IA–B–R combinations. The scheduling
endpoint synthesizes additional pipelines, resulting in 75· (1+3)=300 pipelines.
The BR column also reflects the distinction between algorithm applicability and the evaluated
portfolio. CBR is applicable toBahceciOencan,HennWaescher, andMuterOencan, but is retained
only forBahceciOencanunder the experimental restriction described in Section 5.1. ForFoodmart
andKris, it is excluded by the domain–algorithm mapping because their capacity representations do
not satisfy the requirements of the current CBR configuration.
Result 1.CASOP reduces manual pipeline modeling by deriving context-specific optimization
pipelines from a shared algorithm repository and template across seven diverse instance sets.
5.3. Comparison Against Best Known Solutions
Table 4 reports the VBS–BKS comparison. The columns “# BKS” and “# BKS proven opt.” give
the number of available BKS and the subset for which optimality is proven, respectively. “# CASOP
feasible” gives the number of these instances for which CASOP obtains a feasible solution.
Travel distanceFor PRP, the VBS matches the reported reference values on everySPRPand
SPRP-SSinstance. This is expected because the evaluated pipeline spaces contain exact approaches

---

# Page 20

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
20 Article submitted toINFORMS Journal on Computing
Table 4 Comparison of the CASOP VBS with literature BKS.
Instance set Objective # BKS # BKS proven opt. # CASOP feasible Mean gap to BKS [%]
SPRPdistance 2,400 2,400 2,400 0.000
SPRP-SSdistance 14,300 14,300 14,300 0.000
BahceciOencandistance 1,350 1,350 1,350 0.017
HennWaescherdistance 5,759 5,457 5,759 3.969
MuterOencandistance 270 234 270 5.648
Foodmartdistance 42 42 42 6.961
Krispicking time 295 242 272 5.942
Table 5 Contribution of integrated approaches to the literature-comparison VBS.
Outcome [% of instances] Mean gap to BKS [%]
Instance set Integrated Integrated better Tie Sequential better Full VBS Sequential only Integrated only
SPRP-SSRR-NF 70.2 29.8 0.0 0.000 9.574 0.000
BahceciOencanCBR 3.9 92.0 4.1 0.017 0.067 0.108
covering the respective problem structures. This is also the case forBahceciOencanwith a similarly
small mean gap of 0.017%, primarily driven by the exact CBR approach. ForHennWaescherand
MuterOencan, CBR is not available. Instead, only sequential batching and routing pipelines are
applicable. Despite comparison with BKS obtained by a dedicated exact branch-price-and-cut
approach, the resulting mean gaps are only 3.969% and 5.648%, respectively. The largest mean
gap, 6.961%, occurs forFoodmart. Its two-block layout excludes RR from the applicable routing
algorithms. The use of multiple boxes that cannot be shared between orders also excludes CBR. The
evaluated pipelines therefore only include sequential heuristic batching and routing.
Contribution of integrated approachesForSPRP-SSandBahceciOencan, both sequential pipelines
and an integrated alternative (RR-NF and CBR, respectively) are available. Table 5 compares the
integrated approach with the best sequential pipeline on each instance. The columns “Integrated
better”, “Tie”, and “Sequential better” report the corresponding shares of instances, while “Full
VBS”, “Sequential only”, and “Integrated only” report the mean BKS gaps obtained from the
unrestricted, sequential-only, and integrated-only evaluations.
ForSPRP-SS, RR-NF is strictly better than all sequential pipelines on 70.2% of instances and
ties the best sequential result on the remaining 29.8%. Restricting the VBS to sequential pipelines
increases the mean BKS gap from 0% to 9.574%. ForBahceciOencan, CBR is strictly better than
the sequential VBS on 3.9% of instances. Both integrated and sequential pipelines tie on 92.0%,
and the sequential VBS is better on 4.1%. The mean BKS gap is 0.017% for the full pipeline space,
compared with 0.067% for the sequential pipelines alone and 0.108% for CBR alone. Thus, the
reported VBS results from the exhaustive evaluation of the full pipeline space.

---

# Page 21

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
Article submitted toINFORMS Journal on Computing21
Table 6 Regret of the SBS relative to the VBS.
Instance set Objective SBS Mean𝑝 90 Max
SPRPdistance GIA + SingleOrderBatching + RR 0.00 0.00 0.00
SPRP-SSdistance RR-NF 0.00 0.00 0.00
BahceciOencandistance GIA + CBR 0.09 0.00 6.86
HennWaescherdistance GIA + LS(OrderNrFiFo, RR) + RR 0.55 1.98 14.16
MuterOencandistance GIA + LS(OrderNrFiFo, RR) + RR 0.88 2.71 10.88
Foodmartdistance GIA + LS(OrderNrFiFo, NN) + NN 1.05 0.00 64.42
Kristotal picking time GIA + Savings(NN) + NN + SPT 0.95 2.85 23.93
makespan GIA + Savings(NN) + NN + LPT 2.28 5.63 51.00
on-time rate GIA + DueDate + NN + EDD 1.66 5.00 38.00
Picking time under due datesForKris, feasibility requires that all order due dates are satisfied.
Of the 295 evaluated instances, at least one evaluated pipeline satisfies this requirement for 272
instances, with a mean total-picking-time gap of 5.942%. For the remaining 23 instances, none of
the evaluated pipelines satisfies all due dates, highlighting a limitation of the current algorithm
repository: The constructive DueDate batching method only sorts orders by due date before filling
batches subject to capacity, while EDD similarly only prioritizes the resulting jobs by due date.
Neither method enforces deadline feasibility, and the local-search variants initialized with DueDate
batching subsequently optimize routing distance without preserving due-date feasibility.
Result 2.Through context-aware pipeline synthesis and exhaustive evaluation, CASOP provides
competitive pipelines across all instance sets and leverages strong integrated approaches
where applicable. Against BKS that are 98.4% proven optimal, mean gaps remain below 7%;
remaining gaps and infeasible due-date instances expose limitations of the current repository.
5.4. SBS–VBS Comparison
CASOP generates all optimization pipelines applicable to a specified warehouse context, making
alternative pipelines available for reselection when a fixed choice is no longer adequate. We quantify
the potential for such reselection by identifying the SBS ex-post and comparing its regret with the
VBS. Table 6 reports the VBS–SBS comparison. For each instance set and objective, the “SBS”
column gives the fixed pipeline with the lowest mean regret, followed by its mean, 90th-percentile
(𝑝 90), and maximum regret relative to the VBS.
ForSPRPandSPRP-SS, the SBS matches the VBS on every instance, due to the available exact
solution approaches. The difference is also small forBahceciOencan: CBR is the SBS with a mean
regret of 0.09% and 𝑝90 =0 . Although it attains the VBS on at least 90% of the instances, the
maximum regret of 6.86% shows that another pipeline performs better on individual instances. For
HennWaescherandMuterOencan, fixing one pipeline leads to mean regrets of 0.55% and 0.88%,

---

# Page 22

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
22 Article submitted toINFORMS Journal on Computing
with maximum regrets of 14.16% and 10.88%. Only one item-assignment approach is applicable
on these instance sets and RR solves the routing problem exactly, so the differences between the
evaluated pipelines arise from the batching configuration. ForFoodmart, 𝑝90 is zero, while the
maximum regret reaches 64.42%. Figure S1 of the Online Supplement shows that this result is
driven by the three largest evaluated instances, with 500, 1,000, and 2,000 orders. On these instances,
the SBS, which contains a local-search configuration, exhausts the 240-second limit and its regret
increases to 12.1%, 26.6%, and 64.4%, respectively. ForKris, the SBS for the objectives total
picking time and makespan use the same batching and routing components, Savings(NN) + NN, but
different scheduling rules (SPT and LPT). The SBS for on-time rate uses DueDate batching and
EDD scheduling, thus depending on the objective. Mean regret is 0.95% for total picking time and
2.28% for makespan. For on-time rate, the mean difference is 1.66 pp. The corresponding maximum
regrets are 23.93%, 51.00%, and 38.00 pp.
Result 3.A fixed pipeline is sufficient for the PRP sets, but can incur substantial instance-
specific regret for OBRP and OBRSP, while the best pipeline may also depend on the objective.
CASOP allows alternative context-compatible pipelines to be re-evaluated and reselected.
6. Conclusion and Future Research
Decades of research on warehouse order fulfillment have produced a broad range of specialized
optimization methods, but publicly available reusable implementations remain scarce. Applying
these methods to a particular warehouse setting still requires substantial manual effort from
experts to identify applicable algorithms, connect decision stages, and evaluate alternative solutions.
CASOP addresses this gap by linking an explicit representation of warehouse context and algorithm
requirements with a reusable algorithm repository and problem taxonomy. The domain–algorithm
mapping identifies applicable algorithms based on the context.
Our results across seven heterogeneous instance sets show how CASOP reduces manual pipeline
modeling effort by deriving valid, context-aware optimization pipelines of varying structure from a
warehouse context description using a modular algorithm repository and pipeline template. The
solutions obtained by CASOP are competitive with the best known solutions from the literature:
across all instance sets, mean gaps remain below 7% against the best known solutions, of which
98.4% are proven optimal. Evaluation of the regret of a best fixed pipeline in comparison to a
virtual best solver shows that a fixed pipeline is sufficient for some settings, but can incur substantial
instance-specific regret, while the best pipeline may also depend on the objective.

---

# Page 23

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
Article submitted toINFORMS Journal on Computing23
For settings with due dates, infeasible instances reveal that the current repository lacks methods
that enforce deadline feasibility, a gap that can be addressed by extending the modular algorithm
repository. Future work should therefore extend the repository and taxonomy with additional
algorithms and subproblems and investigate more scalable alternatives to exhaustive pipeline
evaluation as the pipeline space grows. Further research should consider dynamic settings in which
orders, resources, objectives, and the appropriate pipeline change over time. Finally, CASOP’s
explicit representation of warehouse context and algorithm requirements could support LLM-assisted
generation and validation of new optimization components.
Acknowledgments
The authors used ChatGPT (OpenAI) and Claude (Anthropic) to assist with language editing, restructuring, and selected
coding, debugging, and refactoring tasks. All outputs were reviewed and verified by the authors.
References
Bahc ¸eci U, ¨Oncan T (2022) An evaluation of several combinations of routing and storage location assignment
policies for the order batching problem.International Journal of Production Research60(19):5892–5911, URL
http://dx.doi.org/10.1080/00207543.2021.1973684.
Bessai J, Dudenhefner A, D¨ udder B, Martens M, Rehof J (2014) Combinatory logic synthesizer.International
Symposium On Leveraging Applications of Formal Methods, Verification and Validation, 26–40, URLhttp:
//dx.doi.org/10.1007/978-3-662-45234-9_3.
Bischl B, Kerschke P, Kotthoff L, Lindauer M, Malitsky Y, Fr´echette A, Hoos H, Hutter F, Leyton-Brown K, Tierney K,
Vanschoren J (2016) ASlib: A benchmark library for algorithm selection.Artificial Intelligence237:41–58, URL
http://dx.doi.org/10.1016/j.artint.2016.04.003.
Bock S, Bomsdorf S, Boysen N, Schneider M (2025) A survey on the Traveling Salesman Problem and its variants in a
warehousing context.European Journal of Operational Research322(1):1–14, URL http://dx.doi.org/1
0.1016/j.ejor.2024.04.014.
Boysen N, de Koster R (2025) 50 years of warehousing research: An operations research perspective.European Journal of
Operational Research320(3):449–464, URL http://dx.doi.org/10.1016/j.ejor.2024.03.026.
Boysen N, de Koster R, Weidinger F (2019) Warehousing in the e-commerce era: A survey.European Journal of
Operational Research277(2):396–411, URL http://dx.doi.org/10.1016/j.ejor.2018.08.023.
Briant O, Cambazard H, Cattaruzza D, Catusse N, Ladier AL, Ogier M (2023) Lower and upper bounds for the
joint batching, routing and sequencing problem. URL https://arxiv.org/abs/2303.17834, preprint,
arXiv:2303.17834.
Cambazard H, Catusse N, Pansart L (2019) Picker routing and rectilinear TSP. URL https://pagesperso
.g-scop.grenoble-inp.fr/ ˜cambazah/picking/grillons.html , software and benchmark
resources. Accessed July 22, 2026.

---

# Page 24

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
24 Article submitted toINFORMS Journal on Computing
Clements PC, Northrop LM (2001)Software Product Lines: Practices and Patterns(Boston, MA: Addison-Wesley).
de Koster R, Le-Duc T, Roodbergen KJ (2007) Design and control of warehouse order picking: A literature review.
European Journal of Operational Research182(2):481–501, URL http://dx.doi.org/10.1016/j.e
jor.2006.07.009.
Gu J, Goetschalckx M, McGinnis LF (2007) Research on warehouse operation: A comprehensive review.European
Journal of Operational Research177(1):1–21, URL http://dx.doi.org/10.1016/j.ejor.2006.0
2.025.
Henn S, Koch S, Doerner KF, Strauss C, W¨ascher G (2010) Metaheuristics for the Order Batching Problem in Manual
Order Picking Systems.Business Research3(1):82–105, URL http://dx.doi.org/10.1007/BF03342
717.
Heßler K, Irnich S (2024) Exact solution of the single-picker routing problem with scattered storage.INFORMS Journal
on Computing36(6):1417–1435, URLhttp://dx.doi.org/10.1287/ijoc.2023.0075.
Klein JF, Wurster M, Stricker N, Lanza G, Furmans K (2021) Towards ontology-based autonomous intralogistics for
agile remanufacturing production systems.2021 26th IEEE International Conference on Emerging Technologies
and Factory Automation (ETFA), 1–7 (IEEE), URLhttp://dx.doi.org/10.1109/ETFA45728.2021.
9613486.
Klein PS, Schiffer M (2024) RoutingBlocks: An open-source Python package for vehicle routing problems with
intermediate stops.INFORMS Journal on Computing36(4):966–973, URL http://dx.doi.org/10.12
87/ijoc.2023.0104.
Knoll D, Waldmann J, Reinhart G (2019) Developing an internal logistics ontology for process mining.Procedia CIRP
79:427–432, URLhttp://dx.doi.org/10.1016/j.procir.2019.02.116.
Kostovska A, Vermetten D, Doerr C, Dˇ zeroski S, Panov P, Eftimov T (2021) OPTION: optimization algorithm
benchmarking ontology.GECCO ’21: Genetic and Evolutionary Computation Conference Companion, 239–240
(ACM), URLhttp://dx.doi.org/10.1145/3449726.3459579.
M¨ackel D, Winkels J, Schumacher C (2021) Synthesis of scheduling heuristics by composition and recombination.
Optimization and Learning, 283–293 (Springer International Publishing), URL http://dx.doi.org/10.
1007/978-3-030-85672-4_21.
Mages A, Mieth C, Hetzler J, Kallat F, Rehof J, Riest C, Sch ¨afer T (2022) Automatic component-based synthesis
of user-configured manufacturing simulation models.2022 Winter Simulation Conference (WSC), 1841–1852
(IEEE), URLhttp://dx.doi.org/10.1109/WSC57314.2022.10015425.
Meyer A, Kutabi H, Bessai J, Scholtyssek D (2025) CLS-Luigi: Analytics pipeline synthesis. Festa P, ed.,Learning
and Intelligent Optimization, volume 14990 ofLecture Notes in Computer Science, 269–284 (Springer Nature
Switzerland), URLhttp://dx.doi.org/10.1007/978-3-031-75623-8_21.
Mitchell M, Wu S, Zaldivar A, Barnes P, Vasserman L, Hutchinson B, Spitzer E, Raji ID, Gebru T (2019) Model Cards
for Model Reporting.Proceedings of the Conference on Fairness, Accountability, and Transparency, 220–229,
URLhttp://dx.doi.org/10.1145/3287560.3287596.

---

# Page 25

Bischoff et al.:Context-Aware Synthesis of Optimization Pipelines
Article submitted toINFORMS Journal on Computing25
Negri E, Perotti S, Fumagalli L, Marchet G, Garetti M (2017) Modelling internal logistics systems through ontologies.
Computers in Industry88:19–34, URLhttp://dx.doi.org/10.1016/j.compind.2017.03.004.
Pardo EG, Gil-Borr´as S, Alonso-Ayuso A, Duarte A (2024) Order batching problems: Taxonomy and literature review.
European Journal of Operational Research313(1):1–24, URL http://dx.doi.org/10.1016/j.ejor.
2023.02.019.
Petersen CG II, Schmenner RW (1999) An evaluation of routing and volume-based storage policies in an order picking
operation.Decision Sciences30(2):481–501, URL http://dx.doi.org/10.1111/j.1540-5915.19
99.tb01619.x.
Pushkarna M, Zaldivar A, Kjartansson O (2022) Data cards: Purposeful and transparent dataset documentation for
responsible AI.Proceedings of the 2022 ACM Conference on Fairness, Accountability, and Transparency,
1776–1826 (ACM), URLhttp://dx.doi.org/10.1145/3531146.3533231.
Ratliff HD, Rosenthal AS (1983) Order-Picking in a Rectangular Warehouse: A Solvable Case of the Traveling Salesman
Problem.Operations Research31(3):507–521, URL http://dx.doi.org/10.1287/opre.31.3.507.
Valle CA, Beasley JE, da Cunha AS (2017) Optimally solving the joint order batching and picker routing problem.
European Journal of Operational Research262(3):817–834, URL http://dx.doi.org/10.1016/j.e
jor.2017.03.069.
van Gils T, Caris A, Ramaekers K, Braekers K (2019) Formulating and solving the integrated batching, routing, and
picker scheduling problem in a real-life spare parts warehouse.European Journal of Operational Research
277(3):814–830, URLhttp://dx.doi.org/10.1016/j.ejor.2019.03.012.
Vidal T (2022) Hybrid genetic search for the CVRP: Open-source implementation and SWAP* neighborhood.Computers
& Operations Research140:105643, URLhttp://dx.doi.org/10.1016/j.cor.2021.105643.
Wahlen J (2026) Solving the multi-block order batching problem with branch-price-and-cut.European Journal of
Operational Research330(2):398–415, URL http://dx.doi.org/10.1016/j.ejor.2025.08.055.
Wahlen J, Gschwind T (2023) Branch-price-and-cut-based solution of order batching problems.Transportation Science
57(3):756–777, URLhttp://dx.doi.org/10.1287/trsc.2023.1198.
Winkels J, ¨Ozkul F, Sutherland R, L¨ohn J, Wenzel S, Rehof J (2024) Component-based synthesis of structural variants of
simulation models for changeable material flow systems.2024 Winter Simulation Conference (WSC), 1657–1668
(IEEE), URLhttp://dx.doi.org/10.1109/WSC63780.2024.10838927.
Wouda NA, Lan L, Kool W (2024) PyVRP: A high-performance VRP solver package.INFORMS Journal on Computing
36(4):943–955, URLhttp://dx.doi.org/10.1287/ijoc.2023.0055.
Xu L, Hutter F, Hoos HH, Leyton-Brown K (2008) SATzilla: Portfolio-based algorithm selection for SAT.Journal of
Artificial Intelligence Research32:565–606, URLhttp://dx.doi.org/10.1613/JAIR.2490.
Yang Z, Zeng W, Jin S, Qian C, Luo P, Liu W (2025) AutoMMLab: Automatically generating deployable models from
language instructions for computer vision tasks.Proceedings of the AAAI Conference on Artificial Intelligence,
volume 39, 22056–22064, URLhttp://dx.doi.org/10.1609/aaai.v39i21.34358.
# Page 1

Time-dependent Route Calculation in a Rectangular Warehouse
September 23, 2026
1 Notation and basic definitions
We consider a rectangular warehouse withM∈Nparallel aisles of equal lengthL >0. Each aisle contains
NL ∈Npick locations, equally spaced along the vertical direction. The horizontal distance between two
adjacent aisles is denoted byw >0.
The set of all aisle indices is
I:={1,2, . . . , M}.
A subsetA⊆Iof sizek:=|A|contains the aisles that are visited by the route. We enumerate these
aisles in increasing order,
A={a 1, a2, . . . , ak}, a 1 < a2 <· · ·< a k.
The picker walks with constant speedv >0 and spends a deterministic timet p ≥0 per pick. For
j= 1, . . . , kwe denote byn j ∈Nthe number of picks in aislea j. The total number of picks in the route
is
ntot :=
kX
j=1
nj.
2 Aisle visiting order and aisle direction
We assume that the aisles inAare visited in the order
ak, ak−1, . . . , a1,
starting from the lower cross aisle at horizontal coordinatex= 0.
The vertical walking direction in aislea j is represented by a sign parameterδ j ∈ {+1,−1}, where
δj = +1 means that picks in aislea j are processed in increasing vertical coordinate (upwards), and
δj =−1 means decreasing vertical coordinate (downwards).
•Ifk= 1, the single visited aisle is a return aisle, and we set
aret :=a 1, δ 1 := +1 (upwards).
•Ifk >1 andkis even, no return aisle is needed. The walking directions are
δj :=
(
+1,ifjis even (upwards),
−1,ifjis odd (downwards), j= 1, . . . , k.
•Ifk >1 andkis odd, exactly one return aisle is used. We define the first aisle as the return aisle,
aret :=a 1,
and the walking directions by
δj :=
(
+1,ifjis odd (upwards),
−1,ifjis even (downwards), j= 1, . . . , k.
1

---

# Page 2

3 Segment times and route structure
3.1 Vertical traversal times
For each aislea j we define the expected vertical traversal time
Tvert(aj) :=



2L
v ,ifa j =a ret (return aisle),
L
v ,otherwise.
Thus, in a non-return aisle the picker traverses the aisle once (lengthL), while in the return aisle it is
traversed twice (length 2L).
For the unique indexjwitha j =a ret we also define the hypothetical exit time that is in fact the turn
around time:
T (j)
out,norm :=T (j)
in + L
v +n jtp,
whereT (j)
in is the entry time into aislea j (see below).
3.2 Entry and exit times for aisles
We denote byT (j)
in andT (j)
out the entry and exit times for aislea j, respectively. The picker starts at time
Tstart = 0 at the lower cross aisle at horizontal coordinatex= 0. The rightmost visited aislea k is reached
after a horizontal distancea kw, hence
T (k)
in = akw
v .
Forj=k, k−1, . . . ,1 the exit times are given by
T (j)
out =T (j)
in +T vert(aj) +n jtp.
Forj < k, the entry times of the remaining aisles are obtained recursively as
T (j)
in =T (j+1)
out + (aj+1 −a j)w
v .
After finishing in aislea 1, the picker returns horizontally to the origin at (x= 0, y= 0). The total
route duration is therefore
Tend =T (1)
out + a1w
v .
3.3 Active aisle as a function of time
Fort∈[0, T end], the active aisle indexj(t) is defined by
j(t) :=jift∈[T (j)
in , T(j)
out], j∈ {1, . . . , k}.
For timestoutside these intervals, the picker is walking horizontally between aisles and the vertical
position within any aisle does not change.
4 Picker position within an aisle
4.1 Assumption: i.i.d. picks along the aisle
We assume that then j picks in aislea j are independently and identically distributed (i.i.d.) along the
aisle lengthL. Hence, after walking a vertical distancep j ∈[0, L] in aislea j, the expected number of
picks already completed is
E[picks completed after distancep j] = pj
L nj
2

---

# Page 3

4.2 Time since entering aislea j
Fort≥T (j)
in , the expected time elapsed since entering aislea j is the sum of walking and picking time,
t−T (j)
in = pj
v + pj
L nj tp =p j
1
v + njtp
L

Solving forp j yields the expected vertical position in aislea j at timet,
pj(t) = t−T (j)
in
1
v + nj tp
L
4.3 Effective walking speed in aislea j
The total time to traverse the full aisle lengthLin aislea j, including alln j picks, is
Taisle,j = L
v +n jtp
This implies an effective average speed
v(j)
eff = L
L
v +n jtp
= 1
1
v + nj tp
L
5 Set of nodes and visited/remaining nodes over time
5.1 Per-aisle node sets
Each aislea j containsN L discrete pick locations. We represent the pick locations in aislea j by
Nj :={a j} × {1, . . . , NL},
where a node (a j, y) denotes the pick location at vertical level indexyin aislea j.
We define the vertical step length
ℓv := L
NL + 1,
so that the vertical coordinate of pick locationc∈ {1, . . . , N L}is
y(c) =c·ℓ v
The lower cross aisle is located aty= 0, and the upper cross aisle aty=L= (N L + 1)ℓv.
5.2 Effective progress in an aisle
To model visited and remaining nodes over time, we define an effective vertical progressp eff
j (t)∈[0, L]
in aislea j as follows.
Non-return aislesIfa j ̸=a ret (or if no return aisle exists) andt∈[T (j)
in , T(j)
out], we set
peff
j (t) :=p j(t),
wherep j(t) is the expected position defined above.
Return aisleIfa j =a ret is the return aisle andt∈[T (j)
in , T(j)
out,norm] (forward phase), the forward
traversal is not yet counted as visiting pick nodes for the detour calculation. In this case we set
peff
j (t) := 0.
Fort > T (j)
out,norm (return phase), we define
peff
j (t) := min
n
L, v·(t−T (j)
out,norm)
o
,
which corresponds to the actual vertical distance covered from the starting point of the return traversal.
3

---

# Page 4

5.3 Visited and remaining nodes in a given aisle
For any aislea j and timet, the vertical coordinate of node (a j, y) isyℓ v. Using the effective progress
peff
j (t), we define the set of visited nodes in aislea j at timetby
Vj(t) :=

(aj, y)∈ N j
 yℓv ≤p eff
j (t)
	
,
and the set of remaining nodes in aislea j by
Rj(t) :=

(aj, y)∈ N j
 yℓv > peff
j (t)
	
.
5.4 Global sets of visited and remaining nodes
Assume aisles are visited in the ordera k, ak−1, . . . , a1. If at timetthe picker is currently in aislea j (for
somej∈ {1, . . . , k}), the global set of visited nodes is
V(t) :=
k[
i=j+1
Ni ∪V j(t),
and the set of remaining nodes is
R(t) :=
j−1[
i=1
Ni ∪R j(t),
6 Detour calculation
6.1 Detour to already visited nodes
6.1.1 Simple detour from a position in an aisle
We first consider a simplified detour calculation to illustrate the basic idea. Let the picker be at node
(aj, y) withy∈ {1, . . . , N L}.
Detour within the current aisleThe distance from (a j, y) to a pick position previously visited (aj, c)
withc∈ {1, . . . , y−1}is
daj(c) =y−c
The total distance to all such nodes in aislea j is
Saj(y) =
y−1X
c=1
(y−c) =
y−1X
m=1
m= (y−1)y
2
Detour to an adjacent aisleWe consider the detour to all nodes in the adjacent aislea j +1, assuming
that the picker moves down to the lower cross aisle, walks horizontally, and then up in the adjacent aisle.
The distance from (a j, y) to (a j + 1, c) withc∈ {1, . . . , N L}is composed of:
•vertical distanceydownwards in aislea j to (aj,0),
•horizontal distancewfrom (a j,0) to (a j + 1,0),
•vertical distancecupwards in aislea j + 1 from (aj + 1,0) to (a j + 1, c)
Thus,
daj+1(c) =y+w+c.
The total distance over all nodes in aislea j + 1 is
Saj+1(y) =
NLX
c=1
(y+w+c) =N L(y+w) + NL(NL + 1)
2
4

---

# Page 5

Total distance and average detourThe total distance from the current position (a j, y) to all nodes
in the current aisle belowyand to all nodes in aislea j + 1 is
Stot(y) =S aj(y) +S aj+1(y) = (y−1)y
2 +N L(y+w) + NL(NL + 1)
2
The set of considered destination nodes is
Vloc(y) ={(a j, c)|c= 1, . . . , y−1} ∪ {(a j + 1, c)|c= 1, . . . , N L},
with cardinality
|Vloc(y)|= (y−1) +N L.
The corresponding expected (average) distance is
f(y) = Stot(y)
|Vloc(y)| .
This local calculation will be generalized in the next section to the full S-shape route.
6.1.2 Generalized S-shape tour position and average distance
In this section we generalize the detour calculation to a complete S-shape tour visiting the aisles in
A={a 1, . . . , ak}in the ordera k, . . . , a1.
Geometry and distancesAdditional to the definitions in 5, we define the horizontal distance between
aislesa i anda j
distx(ai, aj) =|a j −a i| ·w.
All distances used in this section are measured in physical length units (e.g. meters). If desired, they
can be converted to time units by dividing by the walking speedv.
Global walking directions for detour computationThe forward route directionsδ route
j are
defined in Section 2. For the detour calculation we consider a backward traversal of this route. We
therefore define detour directions by
δdet
j :=−δ route
j , j= 1, . . . , k.
All definitions in this section that refer to a direction useδ det
j .
Start position and pick setsLet
A={a 1, . . . , ak}, a 1 <· · ·< a k,
and consider a start position
s= (x s, ys),
wherex s is a horizontal coordinate andy s a vertical coordinate. We focus here on the case where the
picker starts in an aisle, i.e.x s =a j for somea j ∈Aandy s ∈(0, L).
In the time-dependent setting, the start positions= (x s, ys) at timetcorresponds to the current
picker position in aislea j, i.e.,x s =a j andy s =p j(t).
For each aislea i withi≥j, we define a pick set
Ci ⊆ {1,2, . . . , N L},
containing the pick positions in aislea i that are to be visited by the route.
For the start aislea j the pick set depends on the directionδ det
j and the current heighty s:
Cj(t) =
(
{c∈ {1, . . . , N L} |y(c)< y s},ifδ det
j =−1 (downwards),
{c∈ {1, . . . , N L} |y(c)> y s},ifδ det
j = +1 (upwards),
For all subsequent aislesa i withi > j, the full pick setsC i are determined by the order of the S-shape
tour and the given order profile.
5

---

# Page 6

Entry heights, exit heights, and base timesFor each aislea i withi≥jwe define:
•theentry heighty in
i ∈ {ℓ v,2ℓ v, . . . , NLℓv},
•theexit heighty out
i ∈ {ℓ v, NLℓv},
•thebase distancebase i ≥0, which is the length of the route from the start nodesto the entry node
(ai, yin
i ).
If the start lies in aislea j, we set
basej = 0, y in
j =y s.
The exit heighty out
i in aislea i is determined by the walking directionδ i:
yout
i =
(
ℓv,ifδ det
i =−1 (exit at the bottom of the pick zone),
NLℓv,ifδ det
i = +1 (exit at the top of the pick zone).
Transitions from aislea i to aislea i+1 are performed via the lower or upper cross aisle, depending on
yout
i :
•Bottom transition(y out
i =ℓ v):
(ai, ℓv)→(a i,0)→(a i+1,0)→(a i+1, ℓv),
with length
ddown
trans(i) = 2ℓv + distx(ai, ai+1) = 2ℓv +|a i+1 −a i|w,
and entry height in the next aisle
yin
i+1 =ℓ v.
•Top transition(y out
i =N Lℓv):
(ai, NLℓv)→(a i, L)→(a i+1, L)→(a i+1, NLℓv),
withL= (N L + 1)ℓv and length
dup
trans(i) = 2ℓv + distx(ai, ai+1) = 2ℓv +|a i+1 −a i|w.
and entry height in the next aisle
yin
i+1 =N Lℓv.
In both cases, the base times satisfy the recursion
basei+1 = basei +d trans(i),
whered trans(i) is eitherd down
trans(i) ord up
trans(i), depending on the exit height from aislea i.
Tour position of a pick nodeFor a pick node (a i, c) withc∈C i in aislea i, the vertical distance
from the entry heighty in
i to the pick positiony(c) is
∆i(c) =
y(c)−y in
i
 =
cℓv −y in
i

The tour position of the node (a i, c) is then defined as
τ(a i, c) = basei + ∆i(c), c∈C i.
which represents the total distance along the S-shape route from the start nodesto (a i, c).
Total tour cost and average tour positionThe total tour position cost for a given start heighty s
in aislea j is
tot(ys) =
kX
i=j
X
c∈Ci

basei + ∆i(c)

.
The corresponding average tour position is
fys = tot(ys)
Pk
i=j |Ci|
.
This average measures the expected distance from the start to a randomly chosen pick node in the
considered part of the S-shape route.
6

---

# Page 7

Return aisles in the detour calculationWe now detail the treatment of a return aisle in the detour
calculation. We consider the case wherek >1 is odd and the first visited aislea 1 is a return aisle,
aret :=a 1.
as defined in Section 2. In this case the picker traverses aislea ret twice: once in the forward direction
of the S-shape route and once in the reverse direction.
For the detour analysis we distinguish two phases in the return aisle:
•aforward phase, in which the picker moves througha ret but pick positions ina ret are not yet
considered in the detour measure, and
•areturn phase, in which the picker actively picks ina ret while moving back.
We emphasize that all distances in this section are measured in physical length units (e.g. meters). If
desired, they can be converted to time units by dividing by the walking speedv.
Forward phase in the return aisleConsider first the forward phase in aislea ret, i.e. the time
interval
t∈[T (1)
in , T(1)
out,norm],
whereT (1)
out,norm is the turn-around time defined in Section 3. In this phase the picker moves through
the return aisle according to the route directionδ route
1 , but for the detour calculation we do not consider
any picks ina ret as visited.
In terms of the effective progressp eff
1 (t) introduced in Section 5, this corresponds to
peff
ret(t) := 0 fort∈[T (1)
in , T(1)
out,norm],
that is, the forward traversal withina ret does not increase the set of effectively visited pick locations in
this aisle since all locations are visited again.
For the detour calculation this is equivalent to assuming that the detour starts at the lower cross aisle
of the first non-return aisle. More precisely, we conceptually start the detour at
(aret,0)→(a 2, ℓv),
and then follow the S-shape route through aislesa 2, . . . , ak. All picks considered in the average detour of
the forward phase are thus located in aislesa 2, a3, . . . , ak, and their tour positions are computed using the
general formulas forτ(a i, c), basei,y in
i andy out
i from Section 6.1.2, with the initial entry point (a 2, ℓv).
We define the set of considered pick nodes in the forward phase as
Vfwd =
k[
i=2
{(ai, c)|c∈C i},
and the corresponding total tour position cost as
totfwd =
kX
i=2
X
c∈Ci

basei + ∆i(c)

,
where basei and ∆i(c) are defined as in Section 6.1.2. The average tour position in the forward phase is
then
ffwd = totfwd
|Vfwd| .
Return phase in the return aisleIn the return phase the picker traverses aislea ret in the opposite
direction to the forward run. We consider the detour starting from a given position
s= (a ret, ys)
withy s ∈(0, L) in aislea ret.
For the detour calculation we decompose the total detour into two parts:
1. the internal detour within the return aislea ret, and
2. the detour to all pick nodes in aislesa 2, . . . , ak to the right ofa ret, using the same base distances
basei and entry heightsy in
i as in the forward-phase computation.
7

---

# Page 8

Internal detour within the return aisleThe pick set in the return phase is defined analogously
to the general case:
Accordingly, we define
Cret ={c∈ {1, . . . , N L} |y(c)> y s}.
The internal detour distance within the return aisle from the start positions= (a ret, ys) to a pick position
(aret, c) is the vertical distance
dret(c) =y(c)−y s, c∈C ret
The total internal detour within the return aisle is therefore
Sret(ys) =
X
c∈Cret
dret(c) =
X
c∈Cret

y(c)−y s

,
and the average internal detour is
¯dret(ys) = Sret(ys)
|Cret| .
Detour to aislesa 2, . . . , ak The detour to all pick nodes in aislesa 2, . . . , ak to the right of the
return aisle is treated exactly as in the forward-phase computation. In particular, we use the same base
distances basei and entry heightsy in
i as in Section 6.1.2, corresponding to a conceptual start at the lower
cross aisle ofa ret and subsequent entry into aislea 2 at heightℓ v.
Formally, the detour contribution of picks in aislesa 2, . . . , ak is
Sright(ys) =
kX
i=2
X
c∈Ci

basei + ∆i(c)

,
where basei and ∆i(c) are defined as in Section 6.1.2.
Total detour and average tour position in the return phaseThe total tour position cost in
the return phase is given by the sum of the internal detour within the return aisle and the detour to the
right-hand aisles:
totret(ys) =S ret(ys) +
kX
i=2
X
c∈Ci

basei + ∆i(c)

The corresponding set of visited pick nodes in the return phase is
Vret(ys) ={(a ret, c)|c∈C ret} ∪
k[
i=2
{(ai, c)|c∈C i},
and the average tour position in the return phase is
fret(ys) = totret(ys)
|Vret(ys)| .
This average measures the expected distance from the start positions= (a ret, ys) in the return aisle to
a randomly chosen pick node in the setV ret(ys).
6.2 Detour to picks in non-visited passed aisles
In the previous subsection we have considered detours to already visited pick nodes within the aisles of
the S-shape tour. We now extend the detour calculation to the case where an additional pick is located
in an aisle that isnotin the visited aisle set
A={a 1, . . . , ak}, a 1 <· · ·< a k,
but has already been passed horizontally by the picker.
8

---

# Page 9

6.2.1 Definition of passed non-visited aisles
Let the picker currently be in aislea j, wherea j denotes the index of the current aisle anda j ∈I. The
aisles to be visited are given byA={a 1, . . . , ak} ⊆Iwitha 1 <· · ·< a k and are visited in the order
ak, . . . , a1 as before. We define the set ofupcoming non-visited aislesby
Aup(aj) :={i∈I\A|i < a j},
that is,A up(aj) contains all aisle indices to the left of the current aislea j that are not part of the set of
aisles to be visitedAand that have not yet been passed in the horizontal direction when moving from
the origin atx= 0 towards the rightmost aisle to be visiteda k.
Note that we do not requirea j ∈A; the current aislea j may be any aisle inI.
We assume that an additional pick may be located in one of these aislesa i ∈A pass(aj). For the
detour calculation we consider the picker at the entrance of aislea j, either at the bottom cross aisle
(aj,0) or at the top cross aisle (a j, L), depending on the current aisle direction. The additional detour
thus decomposes into:
•an additional horizontal travel froma j to some aislea i ∈A pass(aj), and
•an additional vertical traversal of aislea i up and down, which means a full double traversal of
length 2Las performed ina ret.
The horizontal distance between aislea j anda i is, as before,
distx(aj, ai) =|a i −a j|w.
Since all aisles inA pass(aj) satisfyi > a j, we have dist x(aj, ai) = (ai −a j)w.
6.2.2 Average horizontal detour to passed aisles
For a fixed current aislea j we define the average additional horizontal distance to the set of passed
non-visited aisles by
∆pass
x (aj) := 1
|Apass(aj)|
X
ai∈Apass(aj)
distx(aj, ai) = w
|Apass(aj)|
X
ai∈Apass(aj)
(ai −a j),
provided thatA pass(aj)̸=∅. This quantity represents the expected additional horizontal distance from
the current aislea j to a randomly chosen aisle inA pass(aj).
6.2.3 Detour for even number of visited aisles
We first consider the case where the number of visited aislesk=|A|is even. In this case the S-shape
route does not contain a return aisle (see Section 2); each aisle inAis traversed exactly once over the
full lengthLin the vertical direction.
When adding a pick in an aislea i ∈A pass(aj), the picker must:
•walk horizontally froma j toa i (and later rejoin the original route),
•traverse aislea i vertically to reach the pick and return to the cross aisle.
Thus, the average additional detour length from aislea j to a randomly chosen passed aislea i ∈A pass(aj)
is
Deven
extra(aj) = ∆pass
x (aj) + 2L,
forkeven andA pass(aj)̸=∅.
If desired, this additional detour can be expressed in time units by dividing by the walking speedv.
6.2.4 Detour for odd number of visited aisles and a return aisle
We now consider the case wherek=|A|is odd, so that there exists a return aislea ret =a 1 according to
Section 2. In this case the S-shape route traversesa ret twice vertically (total vertical length 2L), while
all other aisles inAare traversed once.
Adding an additional pick in a passed non-visited aislea i ∈A pass(aj) may change the structure of
the return in the S-shape route. We distinguish two cases depending on the position of the current aisle
aj relative toa ret.
9

---

# Page 10

Case 1: current aisle to the right of the return aisle (aj > aret)If the current aisle index satisfies
aj > aret, the additional aislea i ∈A pass(aj) can effectively take over the role of the return aisle: instead
of traversinga ret twice, the route can be modified so thata ret is traversed only once, whilea i is used as
the (new) return aisle with a double vertical traversal. In this aggregate view, the net vertical detour
does not increase: one double traversal (ina i) replaces another double traversal (ina ret).
Consequently, in this case the additional detour is dominated by the horizontal displacement froma j
toa i, and the average additional detour length froma j to a randomly chosen passed aislea i ∈A pass(aj)
is
Dodd,right
extra (aj) = ∆pass
x (aj),fora j > aret, kodd.
Case 2: current aisle at or to the left of the return aisle (a j ≤a ret)If the current aisle index
satisfiesa j ≤a ret, the additional hypothetical return ina i ∈A pass(aj) cannot replace the original return
structure in aislea ret sincea ret was already visited. In our approximation we therefore treat the additional
aislea i as anadditionalreturn aisle on top of the existing one. This leads to a true extra vertical detour
of length 2L.
Hence, in this case the average additional detour length froma j to a randomly chosen passed aisle
ai ∈A pass(aj) is again given by the sum of the average horizontal and vertical contributions,
Dodd,left
extra (aj) = ∆pass
x (aj) + 2L,fora j ≤a ret, kodd.
In summary, the additional detour to a pick in a non-visited passed aislea i ∈A pass(aj) can be
expressed in terms of the average horizontal distance ∆ pass
x (aj) and a vertical term 2L, whose presence
depends on the parity ofkand the position of the current aislea j relative to the return aislea ret.
6.3 Detour to picks in non-visited upcoming aisles
In addition to passed non-visited aisles considered in Section 6.2, we now consider the case where an
additional pick is located in an aisle that isnotin the visited aisle set
A={a 1, . . . , ak}, a 1 <· · ·< a k,
and has not yet been reached horizontally by the picker.
6.3.1 Definition of upcoming non-visited aisles
Let the picker currently be in aislea j ∈A(withj∈ {1, . . . , k}), and assume that the aisles inAare
visited in the ordera k, . . . , a1 as before. We define the set ofupcoming non-visited aislesby
Aup(aj) :={i∈I\A|i < a j},
that is,A up(aj) contains all aisle indices to the left of the current aislea j that are not part of the tour
Aand that have not yet been passed in the horizontal direction when moving from the origin atx= 0
towards the rightmost visited aislea k.
We assume that an additional pick may be located in one of these aislesa i ∈A up(aj). As in the
previous subsection, we consider the picker at the entrance of aislea j, either at the bottom cross aisle
(aj,0) or at the top cross aisle (a j, L), depending on the current aisle direction.
6.3.2 Vertical detour contribution of an upcoming aisle
In contrast to the case in Section 6.2, the aisle to be integrated lies in the horizontal direction of the
picker, so there is no horizontal detour to take into account. For this reason, only the vertical detour
needs to be taken into account:
We recall that:
•ifk=|A|is even, the original S-shape route containsnoreturn aisle; each aisle is traversed exactly
once over a vertical distanceL;
•ifkis odd, the route contains a unique return aislea ret =a 1 which is traversed twice vertically,
resulting in a total vertical distance 2Lin that aisle, while all other aisles inAare traversed once.
When adding an additional pick in an upcoming non-visited aislea i ∈A up(aj), this aisle must be
integrated into the S-shape route. From an aggregate perspective, this may either introduce a new double
traversal of length 2L, or replace the existing double traversal ina ret.
We distinguish the following cases.
10

---

# Page 11

6.3.3 Detour for even number of visited aisles
If the number of visited aislesk=|A|is even, the original route has no return aisle. Adding a pick in
a new upcoming aislea i ∈A up(aj) requires usinga i as areturn aislein order to maintain an S-shape
structure.
Thus, the additional vertical detour induced by integratinga i is a full double traversal of length 2L:
Deven,up
extra (aj, ai) = 2L,forkeven anda i ∈A up(aj).
6.3.4 Detour for odd number of visited aisles and a return aisle
If the number of visited aislesk=|A|is odd, the original S-shape route already contains a return aisle
aret =a 1.
Case 1: current aisle to the right of the return aisle (aj > aret)If the current aisle index satisfies
aj > aret, the new aislea i ∈A up(aj) takes over the role of the return aisle. In this case, the route can be
modified so thata ret is traversed only once.
In this aggregate view, the total vertical distance remains unchanged: one double traversal (ina i)
replaces another (ina ret). Hence, the additional vertical detour is
Dodd,right,up
extra (aj, ai) = 0,fora j > aret, kodd, a i ∈A up(aj).
Case 2: current aisle at or to the left of the return aisle (a j ≤a ret)If the current aisle index
satisfiesa j ≤a ret, the existing return structure in aislea ret cannot be replaced by a new return in
ai ∈A up(aj). The additional aislea i therefore acts as asecondreturn aisle on top of the existing one,
leading to a genuine extra double traversal of length 2L.
Consequently, the additional vertical detour is
Dodd,left,up
extra (aj, ai) = 2L,fora j ≤a ret, kodd, a i ∈A up(aj).
Summarizing, the additional detour to a pick in a non-visited upcoming aislea i ∈A up(aj) can be
expressed by a vertical term of size 2Lwhose presence depends on the parity ofkand on the position of
the current aislea j relative to the return aislea ret:
Dup
extra(aj, ai) =



2L, keven,
0, kodd anda j > aret,
2L, kodd anda j ≤a ret.
7 Dynamic integration of an additional order into an S-shape
tour
In this section we describe the second phase of our method, which decides whether and when to integrate
an additional order into an already running S-shape tour in order to reduce the mean order completion
time.
As an introductory setting, we restrict ourselves to the following simplified case:
•Each order consists of exactly one item (one pick node)
•The batch capacity is 4 orders
•At decision time, three orders in the batch are already known (base orders), the fourth order is not
yet known
•The storage policy israndom uniform: each article is assigned to a pick location in the warehouse
independently and uniformly random
•The contained item of each order is an article drawn independently from the same distribution
(random uniform over the article set).
•Order arrivals follow a Poisson process with rateλ >0. Hence interarrival times are independent
and exponentially distributed with meanE[∆] = 1/λ.
In the implementation, the expected interarrival time is fixed to
∆exp :=E[∆] = 28.8 s.
11

---

# Page 12

7.1 Orders, article positions, and batch windows
We consider a stream of customer ordersO={1,2, . . .}arriving over time.
Definition 1(Order).An orderois given by
o=

id(o),I(o), τ arr(o), τ due(o)

,
where
•id(o)∈Nis a unique order identifier,
•I(o)is the set of items in ordero(here, exactly one item),
•τ arr(o)≥0is the arrival time of ordero,
•τ due(o)is an optional due date (not used in the decision logic described here).
Each articleahas a fixed pick location in the warehouse.
Definition 2(Article–location mapping).For each articleathere is a unique storage position
π(a) = (aisle(a),level(a))∈ {1, . . . , M} × {1, . . . , N L}.
In the simplified setting, each orderocontains exactly one articlea(o)and thus induces a single pick
node
P(o) :={π(a(o))}.
We process orders in sliding windows of size 4.
Definition 3(Batch window).Let(o 1, o2, o3, o4)be four orders sorted by non-decreasing arrival time
(and by ID to break ties). We define a batch window
B= (B, o ins),
with
B:={o 1, o2, o3}(base orders), o ins :=o 4 (candidate insert order).
In order to test the algorithm in isolation, batch windows are built sequentially along the time-ordered
stream of orders: if the insert order is not integrated, the window is shifted by 3 orders, otherwise by 4.
7.2 Warehouse instances for base and candidate sets
For a given batch windowB= (B, o ins) we construct two warehouse instances:
•Thebase instanceW base contains only the picks induced by the three base orders,
•thecandidate instanceW cand contains the picks induced by the three base orders plus the candidate
insert order.
Formally, let
P(B) :=
[
o∈B
P(o), P(B ∪ {o ins}) :=P(B)∪P(o ins).
By counting picks per aisle we obtain
nbase
a :=|{(a, y)∈P(B)}|, n cand
a :=|{(a, y)∈P(B ∪ {o ins})}|.
From these counts, the visited aisle sets
Abase :={a|n base
a >0}, A cand :={a|n cand
a >0}
and the corresponding aisle pick vectors
nbase =

nbase
a

a∈Abase , n cand =

ncand
a

a∈Acand
are obtained. Together with the global warehouse parameters (M, N L, w, L, v, tp) this defines two in-
stances of the model described in Sections 1–6.
For the base instanceW base we compute the S-shape route duration
T base
route :=T end(Wbase)
via the segment-time equations in Section 3 or equivalently via the discrete route representation (Sec-
tion 7.3 below).
12

---

# Page 13

7.3 Discrete route representation and time mapping
For each warehouse instanceWwe build a discrete S-shape route as a sequence of points
route =

(x0, y0),(x 1, y1), . . . ,(xN , yN)

,
where (x0, y0) = (0,0) denotes the depot, (x i, yi) are positions on cross and pick aisles, and the last point
is again the depot. The vertical step size is
ℓv = L
NL + 1.
Lett i be the time point at which the picker first reaches point (x i, yi), starting witht 0 = 0. Between
successive route points we have
∆ti = ∆di
v + ∆tpick
i ,
where ∆d i is the physical distance between (x i−1, yi−1) and (x i, yi), and ∆t pick
i accumulates the deter-
ministic pick times for all picks associated with the grid node (x i−1, yi−1). The time stamps satisfy
ti =t i−1 + ∆ti, i= 1, . . . , N.
The overall route duration isT end =t N.
We define two mappings:
•Time→index:
i(t) := max{i∈ {0, . . . , N} |t i ≤t};
•index→time:
t(i) :=t i.
Furthermore, by projecting (xi, yi) onto the discrete pick levels we obtain the first-visit time for each pick
node (a, y):
tfirst(a, y) := min{t i |(x i, yi) = (a, yℓv)}.
7.4 Reference completion time and base OCT
For a batch windowB= (B, o ins) with base ordersB={o 1, o2, o3}we define:
•Arrival times of the base orders:
τi :=τ arr(oi), i= 1,2,3.
•Arrival time of the insert order:
τins :=τ arr(oins).
•Mean arrival time of the base orders:
¯τbase
arr := 1
3
3X
i=1
τi.
•Mean arrival time of all four orders in the candidate set:
¯τcand
arr := 1
4

τ1 +τ 2 +τ 3 +τ ins

.
Since we assume that three orders in the current batch are already known, the algorithm starts when
the third base order has arrived; we therefore define the base completion time as
T base
comp :=τ 3 +T base
route.
The corresponding mean order completion time (OCT) for the base-only scenario is
OCT
base
:=T base
comp −¯τbase
arr .
13

---

# Page 14

7.5 Phase 1: Sampling along the base route with a forecasted arrival
In Phase 1 we assume that the actual arrival time ofo ins is not known. Instead, we use the expected
interarrival time
∆exp = 1
λ = 28.8 s
as a point forecast for the arrival of the next order after the third base order. Formally, we set
bτarr :=τ 3 + ∆exp.
Since the route timing is parameterized relative to the route start (taken atτ 3), the forecasted arrival
time relative to route start is
btins := ∆exp.
We map this to a discrete route index
biins :=i(btins) = max{i|t i ≤∆ exp }.
Sampling points.We consider all discrete route indices
i= 0,1, . . . , N,
with associated timest i and positions (x i, yi), and build a sample for each of these points.
For each sample indexiwe perform the following steps.
7.5.1 State of visited and remaining nodes
At timet i we determine:
•the set of pick nodes that have been visited at least once,
V(t i) :={(a, y)|t first(a, y)≤t i},
•the set of nodes that have not yet been visited,
R(ti) :={(a, y)|t first(a, y)> t i},
•the set of non-visited, already passed aislesA pass(ti) =G pass(xi, ti), cf. Section 6.2,
•the set of non-visited, upcoming aislesA up(ti) =G front(xi, ti),
•whether the picker is currently in the return phase of the return aisle (flag currret(ti)∈ {True,False}).
7.5.2 Probabilistic classification of a new pick
In the simplified setting with random uniform storage and uniform item occurrence, we approximate the
location of the next (unknown) pick node by a uniform distribution over all potential nodes in the layout:
Ntot :={1, . . . , M} × {1, . . . , N L}, N tot :=|N tot|=M N L.
At timet i we use the same four mutually exclusive and exhaustive classes of potential pick nodes that
were introduced in Section 6 (Detour calculation):
•Route nodes(class 1): nodes that are still to be visited on the current route without any deviation,
C1(ti) :=R(t i).
•Backtrack nodes(class 2): nodes already visited on the route, which require a backtrack detour,
C2(ti) :=V(t i).
•Passed non-visited aisle nodes(class 3): all nodes in aisles that are not part ofAbut have been
passed horizontally,
C3(ti) :=
[
a∈Apass(ti)
{a} × {1, . . . , NL}.
14

---

# Page 15

•Upcoming non-visited aisle nodes(class 4): all nodes in aisles that are not part ofAand lie
ahead of the picker,
C4(ti) :=
[
a∈Aup(ti)
{a} × {1, . . . , NL}.
These four classesC 1(ti), . . . ,C4(ti) form a partition ofN tot, and the probabilities for a new pick to
fall into each class are approximated by
pℓ(ti) := |Cℓ(ti)|
Ntot
, ℓ= 1,2,3,4,
with
p1(ti) +p 2(ti) +p 3(ti) +p 4(ti) = 1.
7.5.3 Expected detour at timet i
The detour model from Section 6 yields, for the specific state at timet i, the following quantities:
•D rb(ti): average one-way distance to previously visited pick nodes when backtracking along the
S-shape route (Section 6.1.2),
•D pass(ti): average extra distance to a pick in a non-visited, already passed aisle (Section 6.2),
•D front(ti): average extra distance to a pick in a non-visited, upcoming aisle (Section 6.3).
For a new pick node falling into class 2 (backtrack), the picker has to walk from the current po-
sition back to the node and then return to the current main route; hence the corresponding detour is
approximated as
Dbacktrack(ti) := 2Drb(ti).
Combining the four classes, the expected detour (extra distance) for the unknown next pick at time
ti is
E[D(ti)] =p 2(ti)·D backtrack(ti) +p 3(ti)·D pass(ti) +p 4(ti)·D front(ti).
7.5.4 Expected waiting and additional time
At sampling timet i (measured relative to the route start) the predicted time remaining until the forecasted
arrival of the insert order is
cW(t i) := max{0,∆ exp −t i},
clamped by the remaining base route duration if desired.
LetS ins denote the deterministic pick service time ofo ins. In the simplified case (one item per order)
we have
Sins =t p.
We define the predicted additional time (relative to the current timet i) required to integrateo ins as
d∆T add(ti) :=cW(t i) +E[D(t i)] +S ins.
The predicted total route duration with integrated order is approximated by
bTroute(ti) :=T base
route +E[D(t i)] +S ins.
7.5.5 Predicted completion time and mean OCT
The predicted completion time (return to depot) for the four-order batch, if integration is carried out in
the sense of the model at timet i, is
bTcomp(ti) :=τ 3 +T base
route +d∆T add(ti).
At the same time we use the predicted mean arrival time (under the forecasted arrival ofo ins)
¯τpred
arr := 1
4 (τ1 +τ 2 +τ 3 + (τ3 + ∆exp)).
The resulting predicted mean order completion time (OCT) if the insert order is integrated at time
ti is
OCT
pred
(ti) := bTcomp(ti)−¯τpred
arr .
15

---

# Page 16

7.5.6 Phase-1 integration decision
For each sampling pointt i along the base route we compare the predicted mean OCT with the base-only
OCT:
Phase-1 integration beneficial att i ⇐ ⇒ OCT
pred
(ti)< OCT
base
.
Among all indicesiwe select a Phase-1 candidate integration time
t(1)
∗ := arg min
i
OCT
pred
(ti),
breaking ties in favour of the earliest time. Leti (1)
∗ be the corresponding index.
We define the Phase-1 integration flag
Integrate(1) :=
(
T rue,if OCT
pred
(t(1)
∗ )< OCT
base
,
F alse,otherwise.
Phase 1 thus yields anex anterecommendation: if Integrate (1) = 1, then (under the Poisson-based
forecast and the detour model) integrating the fourth order is predicted to reduce the mean order com-
pletion time.
7.6 Phase 2: Actual integration with the realized arrival time
In Phase 2 we incorporate the realized arrival timeτ ins of the insert order and determine whether and
at which time the actual integration should occur in order to reduce the mean OCT, given the true
information.
7.6.1 Actual insert interval and Phase-2 start time
We first compute the realized insert interval relative to the base route start. The route is assumed to
start at timeτ 3; the raw continuous offset is
∆tactual := max{0, τ ins −max
o∈B
τarr(o)}.
This is mapped onto a route index
iactual :=i(∆t actual).
Using the Phase-1 candidate timet (1)
∗ , we additionally define a Phase-1 waiting time (based on the
forecasted interarrival time):
Wphase 1 :=
(
0,ift (1)
∗ ≥∆ exp,
∆exp −t (1)
∗ ,otherwise.
The effective starting time for Phase 2 (i.e., the time at which we first have both the arrival ofo ins
and the waiting decision from Phase 1) is
t(2)
start := ∆tactual +W phase 1.
The corresponding route index is
i(2)
start :=i(t (2)
start).
Ift (2)
start ≥T base
route, the base route would already have been finished before the order is available; in
this (degenerate) case, no integration is possible within the running tour, and Phase 2 returns the base
scenario.
7.6.2 Exact classification for a single-node insert order
In the simplified setting we assume that the insert order consists of a single pick node:
P(o ins) ={(a ∗, y∗)}.
For this route indexi (2)
start, we compute the current position (xi, yi), the setsV(t i),R(t i), and the aisle
setsA pass(ti),A up(ti) as in Phase 1. Based on this, the insert node (a ∗, y∗) is classified as follows:
16

---

# Page 17

1.Route position:If (a ∗, y∗)∈R(t i), then the node lies on the remaining base route. The picker
can simply visit it without any additional detour. We set
Dactual(ti) := 0,
and label the case asroute.
2.Backtrack position:If (a ∗, y∗)∈V(t i), the node lies in an aisle that has already been visited.
An exact backtrack detour along the S-shape route is necessary. The exact additional distance is
computed as in Section 6.1.2, implemented bycompute detour route back exact, and we set
Dactual(ti) :=D exact
rb (ti),
with labelbacktrack.
3.Passed non-visited aisle:Ifa ∗ ∈A pass(ti), the node lies in a non-visited aisle that has already
been passed horizontally. The exact additional distance (horizontal detour plus a full vertical double
traversal as appropriate) is computed bycompute detour apasswith the target aislea ∗. We set
Dactual(ti) :=D target
pass (ti),
with labelpass.
4.Upcoming non-visited aisle:Ifa ∗ ∈A up(ti), the node lies in a not-yet-reached aisle that is not
in the base set. The exact extra distance is computed bycompute detour aupwith target aislea ∗:
Dactual(ti) :=D target
front (ti),
with labelfront.
7.6.3 Final integration decision
We define:
•actual route duration
T actual
route :=T base
route +D actual(t(2)
∗ ) +S ins +W phase 1,
whereW phase 1 is the waiting time inherited from Phase 1,
•actual completion time
T actual
comp :=τ 3 +T actual
route ,
•actual mean OCT
OCT
actual
:=T actual
comp −¯τcand
arr .
Finally, the algorithm compares the actual mean OCT with the base-only OCT:
Integrate in Phase 2⇐ ⇒ OCT
actual
< OCT
base
,
If integration is beneficial, the order is merged into the running batch at timet (2)
∗ . Otherwise, the
current batch of three orders is completed without integratingo ins, and the next batch window begins
with the subsequent orders.
In summary, the algorithm consists of two phases:
•Phase 1constructs a detour-based forecast model along the base route, using a Poisson-based ex-
pected interarrival time and a uniform storage model to estimate the expected detour and resulting
mean order completion time for integration at each possible route time.
•Phase 2uses the realized arrival time and the exact location of the insert order to find the best
feasible in-tour integration (or a full recomputation), and decides on integration by comparing the
achieved mean order completion time against the base-only scenario.
17

---

# Page 18

7.7 Algorithmic description and pseudocode
In this subsection we summarize the complete two-phase integration procedure in the form of high-level
pseudocode, using thealgorithmandalgorithmicenvironments. The pseudocode is structured to
match the implementation described above.
We assume the following helper functions (their mathematical behaviour is detailed in the previous
sections):
•LoadOrders(·) andLoadArticleMapping(·): read orders and article–position mapping from
JSON input,
•BuildBatchWindows(·): build a sequence of batch windowsB= (B, o ins) of size 3 + 1,
•CreateW arehouseInstanceFromOrders(·): construct a warehouse instance from a set of or-
ders and the article mapping,
•ComputeSegmentTimes(W): computeT (j)
in ,T (j)
out andT end for an instance,
•BuildRouteCache(W): build the discrete S-shape route, time stamps and node first-visit times,
•MapTimeToRouteIndex(t,W) andMapRouteIndexToTime(i,W): map continuous time to
discrete index and vice versa,
•VRGlobal(t,W): compute visited and remaining nodes and return-phase flag at timet,
•G Pass(x, t,W) andG Front(x, t,W): compute sets of passed and upcoming non-visited aisles,
•CalculateDetourEstimate(·): compute expected detourE[D(t)] and probabilitiesp 1, . . . , p4,
•DetourStateForTime(t,W, o ins): compute exact detour and case label for integratingo ins att,
•TheoreticalRouteDuration(W): computeT end for a given instance.
Algorithm 1Dynamic integration over a stream of orders
Require:Order JSON path, article mapping JSON path, warehouse parameters (M, N L, w, L, v, tp),
known batch size 3, total batch capacity 4, expected interarrival ∆ exp = 28.8 s
Ensure:Integration decisions and performance metrics for each batch window
1:O ←LoadOrders(order json path)
2:Π←LoadArticleMapping(mapping json path)
3:W ← ∅ {list of batch-wise results}
4:k←3{number of base orders}
5:K←4{batch capacity}
6:∆ exp ←28.8
7:B 1,B 2,· · · ←BuildBatchWindows(O,known size=k,total size=K)
8:b←1
9:whileb≤number of batch windowsdo
10:B← B b = (B, oins)
11:result←AnalyzeBatchWindow(B,Π, M, N L, w, L, v, tp,∆ exp)
12:Append result toW
13:ifresult.actual case = “not integrated”then
14:b←b+ 1{shift window by 3}
15:else
16:b←b+ 1{in the implementation the order index is advanced by 4}
17:end if
18:end while
19:returnW
The core logic for a single batch window is given in Algorithm 2.
18

---

# Page 19

8 Continuous Phase-1 Formulation
In this section we extend the discrete Phase 1 model from Section 7.5 to a fully continuous formulation.
For each timet∈[0, T base
route] we define a continuous expected detourE[D(t)] and, based on that, a
continuous cost function and a continuous predicted mean order completion time (MOCT). This allows
us to determine the optimal integration time as the minimiser of a continuous function, rather than
restricting attention to the discrete sampling timest i of the route cache.
8.1 Continuous route and phases
For the base instanceW base, the segment timesT (j)
in , T(j)
out and
Tend =T base
route
are computed as in Section 3. These times partition the time interval [0, T end] into alternating horizontal
and vertical phases, including the forward and return traversal of a possible return aisle.
On top of the discrete S-shape route and its time stamps (Section 7.3), we define a continuous route
γ: [0, T end]→R 2, γ(t) = (x(t), y(t)),
.
Definition 4(Continuous route state).Fort∈[0, T end]the continuous route state is
RS(t) =

x(t), y(t),phase(t))
where
•x(t), y(t)are the continuous coordinates of the picker,
•phase(t)is a symbolic label identifying the current segment.
8.2 Continuous progress and class probabilities
In the discrete Phase 1 model, the state (V(t i), R(ti)) of visited and remaining nodes is determined
at discrete times, and the class probabilitiesp ℓ(ti) are obtained by counting nodes inC 1(ti), . . . ,C4(ti)
(Section 7.5). The continuous model replaces these node-based counts with length-based surrogates on
the underlying route.
Definition 5(Continuous progress).Letk=|A|be the number of aisles visited by the base route. Based
on the segment times and the continuous route state, we define

vcont(t), rcont(t)

∈[0,1] 2
as a continuous approximation of the fraction of basis-aisle length that has already been visited and the
remaining fraction, respectively.
The fraction of aisles that are used by the base route is
route share := k
M .
Definition 6(Continuous class probabilities).The probabilities for a new pick to fall into class 1 (route)
and class 2 (backtrack) at timetare given by
p1(t) =route share·r cont(t), p 2(t) =route share·v cont(t).
For classes 3 (passed non-visited aisles) and 4 (upcoming non-visited aisles), we use the aisle sets
Gpass(t) :=G pass(x(t), t), G front(t) :=G front(x(t), t),
defined as in Sections 6.2 and 6.3. Assuming equal lengthLfor all aisles, we define
p3(t) = |Gpass(t)|
M , p 4(t) = |Gfront(t)|
M .
This results in a probability vector(p 1(t), p2(t), p3(t), p4(t))with
p1(t) +p 2(t) +p 3(t) +p 4(t) = 1, t∈[0, T end],
and returns both the probabilities and the underlying continuous progress(v cont(t), rcont(t)).
19

---

# Page 20

8.3 Continuous backtrack detour
In the discrete model, the backtrack detour is computed by enumerating feasible backtrack nodes and av-
eraging their tour distances. The continuous model replaces this enumeration by a phase-aware surrogate
that aggregates backtrack distances over already traversed aisles.
distx(a1, a2) :=|a 2 −a 1| ·w
be the horizontal distance between a continuousx-positiona 1 and aisle indexa 2.
Definition 7(Continuous backtrack detour).Fort∈[0, T end]letRS(t)be the continuous route state with
phase labelphase(t)and position(x(t), y(t)). The continuous backtrack detourD cont
backtrack(t)is defined as
follows.
•Initial horizontal phase (depot to first aisle).In the initial horizontal phase the discrete
model does not admit any feasible backtrack nodes. The continuous model preserves this convention
by setting
Dcont
backtrack(t) := 0,
for alltin this phase.
•Vertical phases in basis aisles.Whenphase(t)corresponds to a vertical movement in some
active aislea jact, the continuous surrogate approximates the discrete average backtrack distance by
a length-based aggregation over already traversed route components. To this end, the local contri-
bution is integrated over time to obtain a phase-consistent approximationD cont
backtrack(t). The active
vertical segment and all fully traversed vertical segments in previously visited aisles contribute to
this surrogate according to their relative vertical lengths; the horizontal distances to the respective
aisles are measured viadist x.
•Horizontal phases after the first visited aisle.In horizontal phases that occur after the first
vertical segment, no new vertical distance is traversed. Thus the continuous backtrack detour is
purely determined by the contributions of the fully traversed vertical segments accumulated so far.
The initial horizontal segment from the depot to the first aisle never contributes to backtracking,
consistently with the discrete model.
•Return aisle.If the picker is in the designated return aislea jret, we distinguish between the
forward and the return direction:
–On the forward traversal ofa jret, the vertical distance in this aisle does not contribute to the
local backtrack length, in analogy to the discrete model.
–On the return traversal ofa jret, the vertical progress in this aisle is treated as a regular vertical
segment and enters the length-based aggregation of backtrack contributions.
This phase- and direction-dependent surrogate combines the vertical progress, horizontal distances
between aisles, and the return-aisle flag into a continuous mapping
t7→D cont
backtrack(t),
interpreted as an approximation of the average round-trip backtrack detour at timet.
8.4 Continuous detours to passed and upcoming aisles
For passed and upcoming non-visited aisles the continuous model uses horizontal-distance based surro-
gates that are consistent with the discrete detour functions.
Definition 8(Continuous detour to passed aisles).Fort∈[0, T end]with continuous position(x(t), y(t))
andphase(t), the average detour to a pick in a passed non-visited aisle is approximated by
Dcont
pass(t)≈ 1
|Gpass(t)|
X
a∈Gpass(t)

vertical contribution(t) + 2 distx(x(t), a)

,
where the vertical contribution matches the underlying S-shape geometry and accounts for whether the
route is currently on the outbound or the return traversal.
20

---

# Page 21

Definition 9(Continuous detour to upcoming aisles).Fort∈[0, T end]the average detour to a pick in
an upcoming non-visited aisle is approximated by a horizontal-distance weighting overG front(t). For a
position(x(t), y(t))and a given setG front(t), the horizontal part is defined as
d
front
x (t) := 1
|Gfront(t)|
X
a∈Gfront(t)
distx(x(t), a).
The horizontal component applies to the phase between the start of the route and entering the first aisle.
During this phase, a horizontal detour is required for unvisited aisles beyond aislea k.
Formally, the continuous surrogate is of the form
Dcont
front(t) =c vert(t) + 2d
front
x (t),
for an appropriate vertical termc vert(t)that is determined by the current phase label.
8.5 Continuous expected detour
Using the continuous class probabilities and detour surrogates, the continuous expected detour is defined
in direct analogy to the discrete formula in Section 7.5.
Definition 10(Continuous expected detour).For each timet∈[0, T end], the continuous expected detour
is
E[D(t)] :=p 2(t)D cont
backtrack(t) +p 3(t)D cont
pass(t) +p 4(t)D cont
front(t),
where
•D cont
backtrack(t)is the continuous backtrack detour,
•D cont
pass(t)is the average detour to a pick in a passed non-visited aisle,
•D cont
front(t)is the average detour to a pick in a non-visited upcoming aisle.
8.6 Analytical interval representation of the continuous expected detour
The continuous expected detour function
t7→E[D(t)]
is not treated as a single global expression. Instead, the S-shape route induces a finite sequence of route
phases on which the geometric and probabilistic structure is homogeneous. Therefore, the route horizon
[0, Tend]
is partitioned into intervals
I={I 1, . . . , Im}, I i = [αi, βi],
with
0 =α 1 < β1 =α 2 <· · ·< β m =T end.
Each interval corresponds to one route phase. The return aisle is deliberately split into an upward
and a downward phase because the expected detour changes qualitatively between these two movements.
On each interval
Ii = [αi, βi],
we introduce the local route time
s=t−α i, s∈[0,∆ i],∆ i :=β i −α i.
The expected detour is represented by a quadratic polynomial in this local time:
E[Di(s)] =c i,0 +c i,1s+c i,2s2, s∈[0,∆ i].
Consequently, the full expected detour is piecewise quadratic:
E[D(t)] =c i,0 +c i,1(t−α i) +c i,2(t−α i)2, t∈[α i, βi].
21

---

# Page 22

Construction of the coefficients.The coefficients
(ci,0, ci,1, ci,2)
are obtained by evaluating the continuous detour model at three local support points
si,1, si,2, si,3 ∈[0,∆ i].
Let
yi,r :=E[D(α i +s i,r)], r= 1,2,3.
Then the coefficients are determined by the interpolation conditions
ci,0 +c i,1si,r +c i,2s2
i,r =y i,r, r= 1,2,3.
Equivalently, the polynomial can be written in Lagrange form:
E[Di(s)] =
3X
r=1
yi,r
3Y
q=1
q̸=r
s−s i,q
si,r −s i,q
.
Expanding this expression gives the coefficients
ci,0, c i,1, c i,2.
The support points are chosen inside the interval in order to avoid artefacts at phase boundaries.
Since the continuous expected detour is analytically at most quadratic on each route phase, this
interpolation reconstructs the phase-wise polynomial exactly up to numerical approximation.
8.7 Analytical waiting-time cost function
We derive the analytical cost of a deliberate waiting time imposed before the route starts. The derivation
builds the expected cost as an arrival-time expectation, integrated piecewise over the route, and collapses
it into a single scalar that carries the entire route geometry.
8.7.1 Setup and modelling assumptions
Let the interarrival time of the next order be exponentially distributed,
T∼Exp(λ)
denote the interarrival time of the next order. Its density and cumulative distribution function are
fT (t) =λe −λt, F T (t) = 1−e −λt, t≥0.
The expected interarrival time is
δ:=E[T] = 1
λ .
Throughout the analytical experiments we setv= 1, so travel distance and travel time coincide and
the expected detourE[D(t)] may be used directly as a time contribution. The deliberate waiting time is
denotedq≥0 (the symbolqavoids confusion with the aisle spacingw).
The route is described bymcontiguous time intervals
Ii = [αi, βi],∆ i =β i −α i, α 1 = 0, β i =α i+1, β m =T end,
each carrying a local expected detour polynomial in the local route times∈[0,∆ i],
E[Di(s)] =c i,0 +c i,1s+c i,2s2.
8.7.2 Contribution of the waiting interval
If an order arrives during the waiting interval [0, q], it is integrated before the route starts. The expected
detour at route start is
E0 :=E[D(0)] =c 1,0,
the constant term of the first route interval. The expected contribution of arrivals during the waiting
interval is therefore the (constant) costE 0 times the probability of arrival in [0, q], taken from the CDF:
K0(q) =E 0 P(T≤q) =E 0

1−e −λq
.
22

---

# Page 23

8.7.3 Contribution of a route interval
If the picker waits for timeq, the route intervalI i occupies theabsolutetime window [q+α i, q+β i]. An
arrival at absolute timetin this window corresponds to local route times=t−q−α i. Its expected cost
contribution is the detour at that local time, weighted by the arrival density:
Consider an interval
Ii = [αi, βi],∆ i =β i −α i,
with local expected detour polynomial
E[Di(s)] =c i,0 +c i,1s+c i,2s2.
If the picker waits for timeq, then the absolute time interval corresponding to route intervalI i becomes
[q+α i, q+β i].
An arrival at absolute timet∈[q+α i, q+β i] corresponds to local route time
s=t−q−α i.
Hence the expected cost contribution of intervalI i is
Ki(q) =
Z q+βi
q+αi

ci,0 +c i,1(t−q−α i) +c i,2(t−q−α i)2
λe−λt dt.
With the substitution
u=t−q−α i,
we obtain
Ki(q) =e −λqλe−λαi
Z ∆i
0
(ci,0 +c i,1u+c i,2u2)e−λu du.
Thus, each route interval contribution has the common factor
e−λq.
Define
Ci(λ) :=λe −λαi
Z ∆i
0
(ci,0 +c i,1u+c i,2u2)e−λu du.
8.7.4 Closed-form moment integrals
The integral inC i(λ) reduces to three exponentially weighted moments
Ak(λ,∆) :=
Z ∆
0
uke−λu du, k= 0,1,2,
which are evaluated in closed form by repeated integration by parts.
MomentA 0.Direct integration:
A0(λ,∆) =
Z ∆
0
e−λu du=

− 1
λ e−λu∆
0 = 1−e −λ∆
λ .
MomentA 1.Integration by parts:
A1(λ,∆) =
Z ∆
0
u e−λu du=

− u
λ e−λu∆
0 + 1
λ
Z ∆
0
e−λu du
=− ∆
λ e−λ∆ + 1
λ · 1−e −λ∆
λ = 1−e −λ∆(1 +λ∆)
λ2 .
MomentA 2.Integration by parts:
A2(λ,∆) =
Z ∆
0
u2e−λu du=
h
− u2
λ e−λu
i∆
0
+ 2
λ
Z ∆
0
u e−λu du
=− ∆2
λ e−λ∆ + 2
λ A1(λ,∆) = 2−e −λ∆
2 + 2λ∆ +λ2∆2
λ3 .
With these the geometry coefficient is explicit,
Ci(λ) =λe −λαi
h
ci,0A0(λ,∆ i) +c i,1A1(λ,∆ i) +c i,2A2(λ,∆ i)
i
.
23

---

# Page 24

8.7.5 Post-route contribution
If the next order arrives only after the route completes,T≥q+T end, an after-route expected cost is
assigned,
Eafter(λ) =T end + nafter
λ ,
wheren after is the expected number of later picks used in the after-route approximation to simulate
that at least three orders are needed to start a batch (same situation as current decision problem). Its
first termT end is the route time that has elapsed without integrating an order to approximate the time
necessary to fulfill the next order. Using the survival probability
P(T≥q+T end) =e −λ(q+Tend),
we get
Kafter(q) =E after(λ)P(T≥q+T end).
Therefore,
Kafter(q) =

Tend + nafter
λ

e−λ(q+Tend).
Equivalently,
Kafter(q) =C after(λ)e−λq,
where
Cafter(λ) =

Tend + nafter
λ

e−λTend .
8.7.6 Total analytical cost function
The total expected cost consists of the deliberate waiting time, the waiting interval contribution, the
route interval contributions, and the post-route contribution:
J(q) =q+K 0(q) +
mX
i=1
Ki(q) +K after(q).
Substituting and collecting the common factore −λq in the interval and post-route terms gives
J(q) =q+E 0

1−e −λq
+
Pm
i=1 Ci(λ) +C after(λ)| {z }
=:C(λ)

e−λq.
Define
C(λ) :=
mX
i=1
Ci(λ) +C after(λ).
Then the analytical waiting-time cost function can be written compactly as
J(q) =q+E 0

1−e −λq
+C(λ)e −λq.
ExpandingE 0(1−e −λq) =E 0 −E 0e−λq and collecting thee −λq terms yields the second, equivalent
form,
J(q) =q+E 0 −E 0e−λq +C(λ)e −λq =q+E 0 +

C(λ)−E 0

e−λq,
that is
J(q) =q+E 0 +

C(λ)−E 0

e−λq.
All dependence onqis contained in the affine termqand the single exponentiale −λq; the entire route
geometry is condensed into the scalarC(λ).
24

---

# Page 25

Consistency of the decomposition.The three arrival regimes partition the positive time axis, so
their probabilities sum to one. With contiguous intervals (α 1 = 0,β i =α i+1,β m =T end) the interval
probabilities telescope,
mX
i=1

e−λ(q+αi) −e −λ(q+βi)

=e −λq −e −λ(q+Tend),
and adding the waiting and post-route probabilities gives

1−e −λq
+

e−λq −e −λ(q+Tend)
+e −λ(q+Tend) = 1.
ThusJ(q) is a genuine, fully partitioned expected cost.
8.8 Relation to predicted mean order completion time
Let ¯τpred
arr denote the predicted mean arrival time of all orders in the batch. The predicted completion
time under waiting timeqcan be written as
bTcomp(q) =τ 3 +T end +J(q),
up to additive constants fixed by the route-start and service-time convention.
Therefore, the predicted mean order completion time satisfies
OCT
pred
(q) = bTcomp(q)−¯τpred
arr =τ 3 +T end −¯τpred
arr| {z }
constant
+J(q),
and minimising the predicted MOCT is equivalent to minimisingJ(q):
q⋆ = arg min
q≥0
J(q) = arg min
q≥0
OCT
pred
(q).
8.9 Transcendence and closed-form minimizer
For fixedλ >0 and fixed interval data, the cost function is
J(q) =q+E 0 + (C(λ)−E 0)e −λq.
Let
B(λ) :=C(λ)−E 0.
Then
J(q) =q+E 0 +B(λ)e −λq.
Because of the terme −λq this function is transcendental inq(forB̸= 0): not a polynomial, not
rational, not algebraic. Nevertheless the minimiser overq≥0 is available in closed form.
8.9.1 First and second derivative
The first derivative is
J ′(q) = 1−λB(λ)e −λq,
and the second derivative is
J ′′(q) =λ 2B(λ)e−λq.
Sinceλ 2 >0 ande −λq >0 for allq, the sign ofJ ′′ equals the sign ofB. In particular, ifB(λ)>0
thenJ ′′ >0 everywhere andJis strictly convex, so a stationary point is the global minimiser.
8.9.2 Stationarity and isolation of the exponential
A stationary point satisfiesJ ′(q) = 0, i.e.
1−λB(λ)e −λq = 0.
Equivalently,
e−λq = 1
λB(λ) .
A positive stationary point exists if and only if
λB(λ)>1.
25

---

# Page 26

8.9.3 Logarithmic solution
Taking the natural logarithm ofe −λq = 1/(λB) and using that ln is the inverse of exp,
−λq= ln 1
λB =−ln(λB) =⇒q ⋆ = 1
λ ln

λB(λ)

.
This interior point is positive if ln(λB)>0, i.e. ifλB >1. Imposing the feasibility constraintq≥0
projects the candidate onto the boundary when it is negative; sinceJis convex forB >0 this yields the
global constrained minimiser
q⋆(λ) = max
n
0, 1
λ ln

λ(C(λ)−E 0)
o
, providedC(λ)> E 0.
Ifλ(C(λ)−E 0)≤1, thenJ ′(0) = 1−λ(C(λ)−E 0)≥0 and the minimum is the boundary solution
q⋆ = 0 (here the max already returns 0, because the logarithm is non-positive).
8.9.4 Degenerate caseC(λ)≤E 0
IfC(λ)≤E 0 thenB(λ)≤0, hence−λBe −λq ≥0 and
J ′(q) = 1−λBe −λq ≥1>0 for allq≥0.
Jis strictly increasing, no interior minimum exists, andq ⋆ = 0. (The max formula is not applicable here,
since the logarithm argumentλ(C−E 0)≤0 is undefined; this is the role of the provisoC > E 0.)
In this caseJ(q) is minimized at
q⋆ = 0.
8.9.5 Optimal cost: cancellation of the geometry factor
The optimal value is
J ⋆ =J(q ⋆).
Forq ⋆ >0, substitutinge −λq⋆
= 1/(λB) intoJmakes the geometry factor cancel exactly:
J ⋆ =q ⋆ +E 0 +B·e −λq⋆
=q ⋆ +E 0 +B· 1
λB = q⋆ +E 0 + 1
λ .
The residual term 1/λ=δ=E[T] is the mean interarrival time, independent of the route geometry. For
q⋆ = 0,
J ⋆ =J(0) =E 0 +B(λ) =C(λ).
8.10 Critical interarrival time
8.10.1 First-order condition at the origin
The critical arrival rateλ ⋆ is the value at which the slope ofJat the origin changes sign. EvaluatingJ ′
atq= 0 (soe −λ·0 = 1),
J ′(0) = 1−λ

C(λ)−E 0

.
The sign ofJ ′(0) separates the two policy regimes: by convexity (forB >0),J ′(0)<0 meansJ
decreases initially, so the minimum is interior (q ⋆ >0, waiting beneficial), whileJ ′(0)≥0 means the
minimum is the boundary (q ⋆ = 0, immediate departure). SettingJ ′(0) = 0 gives the critical condition
λ⋆
C(λ ⋆)−E 0

−1 = 0, i.e.λ ⋆
C(λ ⋆)−E 0

= 1,
and the corresponding critical mean interarrival time is
δ⋆ = 1
λ⋆ .
This valueδ ⋆ is interpreted as the critical expected interarrival time from which waiting becomes
beneficial.
26

---

# Page 27

8.10.2 Fixed-point character and the threshold function
Equationλ ⋆(C(λ ⋆)−E 0) = 1 isnotan algebraic isolation ofλ, becauseC(λ) itself depends onλ: varying
λchanges both the explicit factor andC(λ) simultaneously. It is a root-finding problem for the composed
function
h(λ) :=λ

C(λ)−E 0

−1.
In terms ofδ= 1/λ, waiting is locally beneficial whenever
J ′(0)<0,
i.e. whenever
λ(C(λ)−E 0)>1.
In terms ofδ= 1/λ, this condition becomes
1
δ

C
1
δ

−E 0

>1.
Thus, for a given instance, the side of the threshold on which waiting is beneficial is determined by the
sign of
g(δ) := 1
δ

C
1
δ

−E 0

−1.
8.10.3 Direction of the threshold and limiting behaviour
The sign of the threshold function determines on which side of the threshold positive waiting is beneficial.
With
h(λ) :=λ(C(λ)−E 0)−1,
we have
g(δ) =h(1/δ).
Since
J ′(0) = 1−λ(C(λ)−E 0),
it follows that
g(δ) =−J ′(0).
Hence
g(δ)>0⇐ ⇒J ′(0)<0,
so that the cost initially decreases when a positive waiting time is introduced. Therefore positive waiting
is beneficial exactly wheng(δ)>0.
We next compute the limiting behaviour ofg. Asδ→ ∞, we haveλ↓0. For each route interval,
Ci(λ) =λe −λαi
Z ∆i
0
(ci,0 +c i,1u+c i,2u2)e−λu du
and therefore
λCi(λ)→0.
Thus
λCroute(λ)→0.
For the post-route term,
λCafter(λ) =λ

Tend + nafter
λ

e−λTend = (λTend +n after)e−λTend →n after.
Moreover,λE 0 →0. Consequently,
lim
δ→∞
g(δ) = lim
λ↓0
[λC(λ)−λE 0 −1] =n after −1.
The opposite limit requires more care. Asδ↓0, we haveλ→ ∞. The leading contribution of the
route part does not vanish, because the first interval starts atα 1 = 0. Assuming ∆ 1 >0 andE 0 =c 1,0,
we obtain
C1(λ) =λ[c 1,0A0(λ,∆ 1) +c 1,1A1(λ,∆ 1) +c 1,2A2(λ,∆ 1)],
27

---

# Page 28

where
A0(λ,∆) = 1−e −λ∆
λ ,
A1(λ,∆) = 1−e −λ∆(1 +λ∆)
λ2 ,
and
A2(λ,∆) = 2−e −λ∆(2 + 2λ∆ +λ2∆2)
λ3 .
Hence
C1(λ) =c 1,0(1−e −λ∆1) + c1,1
λ

1−e −λ∆1(1 +λ∆ 1)

+ c1,2
λ2

2−e −λ∆1(2 + 2λ∆1 +λ 2∆2
1)

.
SinceE 0 =c 1,0, this gives
λ(C1(λ)−E 0)→c 1,1.
For all later route intervalsi≥2, the factore −λαi withα i >0 implies
λCi(λ)→0.
Similarly, sinceT end >0,
λCafter(λ) = (λTend +n after)e−λTend →0.
Therefore
lim
δ↓0
g(δ) = lim
λ→∞
[λ(C(λ)−E 0)−1] =c 1,1 −1.
Consequently, the frequent-order regime leads to immediate departure only if
c1,1 <1.
Under the two conditions
c1,1 <1 andn after >1,
we have
lim
δ↓0
g(δ)<0,lim
δ→∞
g(δ)>0.
Sincegis continuous on (0,∞), the intermediate value theorem implies that at least one critical valueδ ⋆
exists with
g(δ ⋆) = 0.
If this crossing is unique, or more generally if the waiting region is an interval of the form (δ ⋆,∞),
then
q⋆ = 0 forδ < δ ⋆,
whereas
q⋆ >0 forδ > δ ⋆.
Thusδ ⋆ is the critical mean interarrival time at which the policy switches from immediate departure to
positive waiting.
Without this one-threshold property,gmay be non-monotone due to the route-dependent terms in
Croute(λ). In that case, the set
{δ >0 :g(δ)>0}
should be interpreted as the waiting region, andδ ⋆ denotes the relevant boundary of that region rather
than necessarily a unique global threshold.
8.10.4 Transcendence
Althoughq ⋆(λ) has a closed form for fixedλ, the critical valueλ ⋆ (and henceδ ⋆) generally does not. The
functionλC(λ) is a finite sum of exponential termse −λαi,e −λβi ande −λTend with several distinct decay
rates, each multiplied by a polynomial (respectively rational) coefficient inλ.
Consequentlyh(λ) = 0 is a transcendental (exponential-sum) equation that admits no elementary
closed-form root and is solved numerically.
8.11 Numerical solution procedure
The analytical representation yields three quantities of interest:
q⋆,J ⋆, andδ ⋆.
28

---

# Page 29

8.11.1 Optimal waiting time for fixedλ
For a fixed expected interarrival time
δexp = 1
λ ,
the arrival rate is
λ= 1
δexp
.
In the experiments, the default value is
δexp = 28.8.
Givenλ, the interval data are constructed and the scalarC(λ) is computed. The optimal waiting
time is then evaluated by the closed-form expression
q⋆(λ) = max

0, 1
λ ln(λ(C(λ)−E 0))

,
wheneverC(λ)> E 0. Otherwise,
q⋆(λ) = 0.
The optimal cost is
J ⋆ =J(q ⋆).
8.11.2 Critical mean interarrival time
The critical mean interarrival time is obtained by solving
h(λ) :=λ(C(λ)−E 0)−1 = 0.
The search interval is specified in terms of mean interarrival times
δmin ≤δ≤δ max.
This corresponds to the rate interval
λ∈
 1
δmax
, 1
δmin

.
A root exists in the interval only if there is a sign change:
h
 1
δmax

·h
 1
δmin

≤0.
If no sign change is present, no critical value is reported for this instance within the search range. When
a sign change is present, a bracketing root-finder (Brent’s method) computes
λ⋆.
The critical mean interarrival time is then
δ⋆ = 1
λ⋆ .
8.11.3 Batch enumeration over aisle combinations
For a full experiment, all possible distributions of a fixed number of picks over theMaisles are enumerated.
For
n= (n 1, . . . , nM),
MX
a=1
na =n picks,
the probability under a uniform aisle model is
P(n) = npicks!QM
a=1 na!
 1
M
npicks
.
For each combinationn, a warehouse instance is constructed, the interval data are generated, and the
quantities
q⋆(n), J ⋆(n), δ ⋆(n)
are computed.
29

---

# Page 30

The probability-weighted expected optimal waiting time is
E[q⋆] =
X
n
P(n)q⋆(n),
and the probability-weighted expected optimal cost is
E[J ⋆] =
X
n
P(n)J ⋆(n).
For the critical threshold, only combinations for which a root exists in the specified search interval
contribute to the conditional expectation
E[δ⋆ |δ ⋆ exists] =
P
n:δ⋆(n) exists P(n)δ⋆(n)
P
n:δ⋆(n) exists P(n) .
8.12 Worked examples for verification
We illustrate the full pipeline on two instances with identical arrival statistics (δ= 28.8, i.e.λ= 5/144,
andn after = 3) but different route geometry. All numerical values were verified independently by direct
minimisation ofJ(q).
8.12.1 Instance A128 (boundary case)
AislesA={1,2,8}, route lengthT end = 84, andE 0 =c 1,0 = 0 (the first phase has zero detour, so
B(λ) =C(λ)). The eight interval contributionsC i and their sum are listed in Table 1.
iphase [α i, βi]{c i,0, ci,1, ci,2}C i
1 to first entry [0,8]{0,0,0}0.0000
2 vertical [8,25]{0,0, 1
136 }0.2048
3 horizontal [25,31]{ 17
8 , 1
8 , 1
8 }0.3086
4 vertical [31,48]{ 59
8 , 1
4 , 1
136 }1.5041
5 horizontal [48,49]{ 55
4 , 7
4 ,0}0.0942
6 return up [49,66]{ 31
2 ,0,0}1.2606
7 return down [66,83]{ 147
4 ,0, 1
136 }1.6837
8 after last aisle [83,84]{ 447
8 ,2,0}0.1087
Croute =P
i Ci 5.1648
Table 1: Interval contributions for A128 atλ= 5/144.
The post-route contribution is
Cafter =

84 + 3
λ

e−λ·84 = (84 + 86.4)e−35/12 = 170.4·0.0541 = 9.2210,
soC(λ) = 5.1648 + 9.2210 = 14.3858 andB=C−E 0 = 14.3858. The decision number is
λB= 5
144 ·14.3858 = 0.4995<1 =⇒J ′(0) = 1−λB= 0.5005>0.
Henceq ⋆
raw = 1
λ ln(λB)≈ −19.99<0 is infeasible, and
q⋆ = 0, J ⋆ =J(0) =C(λ) = 14.3858.
The critical rate, solvingh(λ) = 0 with the fullC(λ), isλ ⋆ = 0.020185, i.e.δ ⋆ = 49.54. Since the
experiment usesδ= 28.8< δ ⋆, immediate departure is optimal.
8.12.2 Instance A2 (interior case)
AisleA={2}, route lengthT end = 38, andE 0 =c 1,0 = 21
4 = 5.25 (the first phase has a constant nonzero
detour). The four interval contributions are listed in Table 2.
The post-route contribution is
Cafter =

38 + 3
λ

e−λ·38 = (38 + 86.4)e−95/72 = 124.4·0.2673 = 33.2501,
30

---

# Page 31

iphase [α i, βi]{c i,0, ci,1, ci,2}C i
1 to first entry [0,2]{ 21
4 ,0,0}0.3522
2 return up [2,19]{ 21
4 ,0,0}2.1836
3 return down [19,36]{35,0, 1
136 }8.2069
4 after last aisle [36,38]{ 145
4 , 221
112 , 19
112 }0.7385
Croute =P
i Ci 11.4812
Table 2: Interval contributions for A2 atλ= 5/144.
soC(λ) = 11.4812 + 33.2501 = 44.7313 andB=C−E 0 = 44.7313−5.25 = 39.4813. Now
λB= 5
144 ·39.4813 = 1.3709>1 =⇒J ′(0) = 1−λB=−0.3709<0,
so an interior minimum exists,
q⋆ = 1
λ ln(λB) = 28.8·ln(1.3709) = 9.085, J ⋆ =q ⋆ +E 0 + 1
λ = 9.085 + 5.25 + 28.8 = 43.135.
The critical rate isλ ⋆ = 0.053428, i.e.δ ⋆ = 18.72. Since the experiment usesδ= 28.8> δ ⋆, positive
waiting is optimal.
8.12.3 Comparison and interpretation
Table 3 contrasts the two instances. With identicalλandn after, the qualitative difference is driven
entirely by the route length through the dampinge −λTend of the post-route term.
quantity A128 A2
Tend 84 38
E0 0 5.25
P(no arrival) =e −λTend 5.41% 26.73%
Eafter 170.4 124.4
Croute 5.16 11.48
Cafter 9.22 33.25
C(λ) 14.39 44.73
λB0.50 1.37
q⋆ 0 (boundary) 9.085 (interior)
J ⋆ 14.39 43.135
δ⋆ 49.54 18.72
Table 3: Comparison of the boundary and interior instance.
Two observations make the mechanism transparent. First, the route geometry alone never justifies
waiting: numerically max λ λ Croute(λ)≈0.18 for A128, far below the threshold 1, because the detour
E[D(t)] is small early in the route (where the arrival densityλe −λt is large) and large late (where the
density is small) – an anticorrelation that keeps the weighted integral small. The waiting incentive can
only come from the post-route term. Second, although A2’s conditional after-route loadE after = 124.4 is
smallerthan A128’s (170.4), its short route damps that term only weakly (e −λTend = 0.27 versus 0.05),
soC after survives, dominatesC(λ) (74% versus 64%), and pushesλBabove 1. The long route of A128
suppresses the same term below the threshold, yieldingq ⋆ = 0.
8.13 Extension to multi-line orders
The continuous expected detourE[D(t)] derived above models the integration of an order consisting of
asinglepick node. We now extend it to an order consisting ofκ≥1 order lines, i.e.κpick nodes that
become knownsimultaneouslyupon arrival of the order. The crucial structural observation is that this
extension touches only the per-time detour function: every downstream quantity (C i(λ),C(λ),q ⋆,J ⋆,
δ⋆, and the transcendence argument) is left formally unchanged.
8.13.1 Setup and the key reduction
We retain the modelling assumptions of Section 7 (random-uniform storage, independently drawn arti-
cles). Consequently theκorder lines of one order areκindependent, identically distributed pick nodes,
each uniform overN tot ={1, . . . , M} × {1, . . . , N L}. Each line independently falls into one of the four
31

---

# Page 32

classes of Section 7.5 with thesingle-lineprobabilitiesp ℓ(t),ℓ∈ {1,2,3,4}; the joint class assignment of
theκlines is therefore Multinomial(κ;p 1, . . . , p4).
Because an order arrives as a whole at a single instant, the picker position at that instant is determined
by the route timetalone. Hence the expected extra route length required to integrate allκlines is again
a function oftonly,
t7− →E[D(t;κ)],
and the analytical waiting-time cost function of Section 8.7 applies verbatim withE[D i(s)] replaced by
itsκ-line counterpartE[D i(s;κ)].
8.13.2 Class decomposition and the synergy principle
The total integration detour decomposes additively over the three cost-bearing classes (route nodes incur
no detour),
E[D(t;κ)] =E

Dbt(t;κ)

| {z }
class 2
+E

Dpass(t;κ)

| {z }
class 3
+E

Dfront(t;κ)

| {z }
class 4
.(1)
By linearity of expectation, the three class terms may be computed independently and added, even
though several classes are populated simultaneously (e.g. one line on a backtrack node and one on a
passed non-visited aisle). The combination over lines is therefore handled at the level ofprobabilities; the
sub-additivity of the routing cost (“synergy”) enters onlywithineach class.
Two synergy mechanisms appear, distinguished by the geometry of the class:
•Coverage(vertical traversal of non-visited aisles). A non-visited aisle that is hit by one or more
lines is opened and traversedonce; multiple lines in the same aisle share the double traversal 2L.
The relevant statistic is the set ofdistinctaisles hit.
•Extreme value(backtrack reach and lateral excursions). When several lines require travelling
along an already-walked path or a lateral spur, the picker reaches thefarthesttarget and serves the
nearer ones en route. The relevant statistic is themaximumreach, not the sum.
The asymmetry reflects “retracing an existing path” (backtrack: pure extreme value, no coverage) versus
“creating new spurs” (non-visited aisles: coverage in the vertical, extreme value in the lateral).
8.13.3 Backtrack contribution (extreme value)
We model the one-way backtrack reach of a single class-2 line as uniform on [0, S(t)], whereS(t) is
calibrated so that the single-line round-trip average equals the existing backtrack detour,
E[round trip|1 line] =S(t) =D backtrack(t),maximal round trip = 2D backtrack(t).
Ifmof theκlines fall into class 2, the combined backtrack is the round trip to the farthest of them, with
expectation 2S m
m+1 (expected maximum ofmi.i.d. uniforms). Averaging overm∼Binomial(κ, p 2(t))
and using the identity P
m
 κ
m
 pm(1−p)κ−m
m+1 = 1−(1−p)κ+1
(κ+1)p yields the closed form
E

Dbt(t;κ)

=ψ

κ, p2(t)

Dbacktrack(t), ψ(κ, p) = 2− 2
(κ+ 1)p

1−(1−p) κ+1

. (2)
The multiplier satisfies
ψ(1, p) =p, ψ(κ, p)
κ→∞
− − − − →2,
so forκ= 1 the term reduces to the single-line contributionp 2 Dbacktrack, and for many lines it saturates
at the full reach 2D backtrack. This is the continuous, randomised counterpart of the discrete expected-
maximum used for the precise treatment of the return aisle in the route-distance model.
8.13.4 Non-visited aisles (coverage and lateral extreme value)
For a non-visited aisleawe write the per-aisle detour as the sum of a vertical termV(a)∈ {0,2L}
(determined by the parity ofkand the position ofarelative to the return aisle, exactly as in Sections 6.2
and 6.3) and a lateral termH(a) = 2 dist x(a).
32

---

# Page 33

Coverage of the vertical traversals.Each line lands in a given aisle with probability 1/M; the
probability that a given non-visited aisle is hit by at least one of theκlines is
πκ := 1−

1− 1
M
κ
.(3)
Since a hit aisle is traversed once regardless of how many lines fall into it, the expected vertical contribution
is the coverage-weighted sum
E[vertical] =π κ
X
a∈Gpass(t)∪Gfront(t)
V(a).(4)
The factorπ κ isconstant in the local route times; it multiplies the same (piecewise-quadratic) vertical
profile as in the single-line case. Forκ= 1,π 1 = 1/Mrecovers the single-line vertical contribution.
Lateral excursion as an extreme value.Several non-visited aisles on one side share a single lateral
excursion reaching only the farthest hit aisle. For a setGof non-visited aisles, order the distinct horizontal
distances 0 =δ 0 < δ 1 <· · ·< δ r and letN ≥j :=
{a∈G: dist x(a)≥δ j}
. The expected round trip to
the farthest hit aisle is
Λκ(G) := 2
rX
j=1
(δj −δ j−1)
h
1−

1− N≥j
M
κi
.(5)
The passed and upcoming sets are treated as separate excursions. Forκ= 1,
Λ1(G) = 2
M
X
a∈G
distx(a) = 1
M
X
a∈G
H(a),
and forκ→ ∞, Λ κ(G)→2δ r (the farthest aisle).
8.13.5 Assembled multi-line expected detour
Collecting (2), (4) and (5) gives the multi-line expected detour
E[D(t;κ)] =ψ

κ, p2

Dbacktrack +π κ
X
a∈Gpass∪Gfront
V(a) + Λ κ

Gpass

+ Λκ

Gfront

, (6)
with all state quantities evaluated at route timet.
Definition 11(Consistency with the single-line model).Forκ= 1,(6)reduces to the single-line expected
detour of Section 7.5,
E[D(t; 1)] =p 2 Dbacktrack +p 3 Dpass +p 4 Dfront =E[D(t)].
Proof.Byψ(1, p 2) =p 2 the backtrack term isp 2Dbacktrack. Byπ 1 = 1/Mand Λ 1(G) = 1
M
P
a∈G H(a),
the passed contribution is
1
M
X
a∈Gpass
V(a) + 1
M
X
a∈Gpass
H(a) = 1
M
X
a∈Gpass

V(a) +H(a)

= |Gpass|
M Dpass =p 3 Dpass,
usingp 3 =|G pass|/Mand thatD pass is the average ofV(a)+H(a) overG pass. The upcoming contribution
givesp 4Dfront analogously.
8.13.6 Waiting-interval value and the cost pipeline
The waiting-interval cost requires the detour at route start,t= 0, where the picker is at the depot, no
aisle has been visited (p 2 = 0,G pass =∅,G front =I\A). Evaluating (6) att= 0 gives the multi-line
waiting-interval value
E0(κ) :=E[D(0;κ)] =π κ
X
a∈I\A
V(a) + Λ κ

I\A

,(7)
which replacesE 0 =c 1,0 in the cost function and grows withκ. WithE[D(t;κ)] inserted into the
interval construction of Section 8.6, the coefficients (c i,0, ci,1, ci,2), the scalarC(λ), the minimiserq ⋆(λ),
the optimal costJ ⋆ and the critical interarrival timeδ ⋆ are obtained exactly as in Sections 8.7–8.10, now
asκ-dependent quantities.
33

---

# Page 34

8.13.7 Consequence for the piecewise-quadratic interpolation
The coverage multiplierπ κ in (4) is constant in the local route times, so the vertical contribution
remains exactly quadratic on each phase and the three-point interpolation of Section 8.6 stays exact. By
contrast,ψ(κ, p 2(s)) and Λκ depend nonlinearly on the state throughp2(s) and the hit probabilities, so the
backtrack and lateral contributions are in general no longer quadratic ins; the three-point interpolation
then provides a quadratic approximation on each phase. Sincep 2(s) is small and vanishes early in the
route, the approximation is expected to be tight; it can be checked by adding a fourth support point per
phase and confirming that the cubic coefficient is negligible.
34

---

# Page 35

Algorithm 2Analyze one batch window (B, o ins)
Require:Batch windowB= (B, o ins) with|B|= 3, mapping Π, warehouse parameters
(M, NL, w, L, v, tp), expected interarrival time ∆ exp
Ensure:Integration decision and performance metrics for this batch
1:Extract base orderso 1, o2, o3 fromB
2:τ i ←τ arr(oi) fori= 1,2,3
3:τ ins ←τ arr(oins)
4:¯τ base
arr ← 1
3(τ1 +τ 2 +τ 3)
5:¯τ cand
arr ← 1
4(τ1 +τ 2 +τ 3 +τ ins)
6:W base ←CreateW arehouseInstanceFromOrders(B,Π, M, NL, w, L, v, tp)
7:W cand ←CreateW arehouseInstanceFromOrders(B ∪ {oins},Π, M, N L, w, L, v, tp)
8:(T (j)
in , T(j)
out, Tbase
route)←ComputeSegmentTimes(W base)
9:cache←BuildRouteCache(W base)
10:N←length of cache.route
11:T base
comp ←τ 3 +T base
route
12: OCT
base
←T base
comp −¯τbase
arr
13:S ins ←number of items ino ins ×t p
14:i est ←MapTimeToRouteIndex(∆ exp,W base)
15:Initialize empty list of samplesS ← ∅
16:fori= 0 toNdo
17:t i ←MapRouteIndexToTime(i,W base)
18:(x i, yi)←position at indexifrom cache.route
19:(V(t i), R(ti), peff(ti),curr ret(ti))←VRGlobal(t i,W base)
20:G pass(ti)←G Pass(xi, ti,W base)
21:G front(ti)←G Front(xi, ti,W base)
22:est←CalculateDetourEstimate(W base, ti, xi, yi, Gfront(ti), Gpass(ti),|V(t i)|,|R(t i)|,curr ret(ti))
23:E[D(t i)]←est.expected detour
24: cW(t i)←max{0,∆ exp −t i}
25: d∆T add(ti)← cW(t i) +E[D(t i)] +S ins
26: bTroute(ti)←T base
route +E[D(t i)] +S ins
27: bTcomp(ti)←τ 3 +T base
route +d∆T add(ti)
28:¯τ pred
arr ← 1
4(τ1 +τ 2 +τ 3 + (τ3 + ∆exp))
29: OCT
pred
(ti)← bTcomp(ti)−¯τpred
arr
30:Store sample with fields (i, t i, xi, yi,E[D(t i)],bTcomp(ti), OCT
pred
(ti)) inS
31:end for
32:(i (1)
∗ , t(1)
∗ )←arg min (i,ti)∈S OCT
pred
(ti)
33:Integrate (1) ←1

OCT
pred
(t(1)
∗ )< OCT
base
34:ift (1)
∗ ≥∆ exp then
35:W phase 1 ←0
36:else
37:W phase 1 ←∆ exp −t (1)
∗
38:end if
39:∆t actual ←max{0, τ ins −max(τ 1, τ2, τ3)}
40:i actual ←MapTimeToRouteIndex(∆t actual,W base)
41:t (2)
start ←∆t actual +W phase 1
42:i (2)
start ←MapTimeToRouteIndex(t (2)
start,W base)
43:ift (2)
start ≥T base
route then
44:returnresult with case “not integrated” and base metrics
45:end if
46:Extract pick nodesP(o ins)
47:if|P(o ins)| ̸= 1then
48:T cand
route ←TheoreticalRouteDuration(W cand)
49:D full ←T cand
route −T base
route
50:T full
comp ←τ 3 +T cand
route
51: OCT
full
←T full
comp −¯τcand
arr
52:if OCT
full
< OCT
base
then
53:returnresult with case “full recompute” and metrics based onT cand
route
54:else
55:returnresult with case “not integrated”
56:end if
57:end if
58:(a ∗, y∗)←the single pick node inP(o ins)
59:Initialize best actual index and detour:i (2)
∗ ←i (2)
start,D best ←+∞, case label case best ←“unclassified”
60:fori=i (2)
start toNdo
61:t i ←MapRouteIndexToTime(i,W base)
62:(x i, yi,case i, Dactual(ti))←DetourStateForTime(t i,W base, oins)
63:ifD actual(ti)< D best then
64:D best ←D actual(ti)
65:i (2)
∗ ←i
66:case best ←case i
67:end if
68:end for
69:ifcase best = “full recompute”then
70:Same as multi-pick case above (computeT cand
route, compare OCT)
71:else
72:T actual
route ←T base
route +D best +S ins +W phase 1
73:T actual
comp ←τ 3 +T actual
route
74: OCT
actual
←T actual
comp −¯τcand
arr
75:if OCT
actual
< OCT
base
then
76:returnresult with case case best and metrics based onT actual
route
77:else
78:returnresult with case “not integrated” and base metrics
79:end if
80:end if
35
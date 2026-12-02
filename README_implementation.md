# Implementation notes

These notes explain how my solution works: the overall pipeline first, then every function.
Part 1 (geometry) is about finding a valid path; Part 2 (dynamics) is about making the simulated robot follow it while holding the cube.

## Status

| Part | File | Status |
|---|---|---|
| I. Inverse geometry (`computeqgrasppose`) | `inverse_geometry.py` | ✅ Done and verified (both hands < 0.4 mm / 0.05° from the hooks, no collision, joint limits respected) |
| II. Motion planning (`computepath`) | `path.py` | ✅ Done and verified (tested on several random seeds: grasp kept along the whole path, 0 collisions, 0 joint-limit violations, max joint step ≈ 0.07 rad, cube lifted over the obstacle to z ≈ 1.1 m) |
| Part 2.I Trajectory (`maketraj`) | `trajectory.py` | ✅ Level 1: least-squares (QP) Bezier fit of the path with joint limits; zero velocity and acceleration at both ends; duration from velocity / acceleration limits |
| Part 2.II Control law (`controllaw`) | `control.py` | ✅ Inverse dynamics + squeeze + feedforward. The cube is lifted, carried over the obstacle and placed within 0.1 cm of the target |
| Part 2.III Robustness | `path.py` | ✅ Obstacle margin (funnel) and rotation-aware planner. 20/21 noisy cases succeed (position noise, rotated starts and targets up to 60°) |

## The big picture

The robot (Nextage) must pick up the cube with **both hands** and carry it to the green target, **around the obstacle**, without letting go and without hitting anything.

```
            top view of the table

   start ■                              ■ goal (green box)
  (0.33,-0.30)                          (0.40, 0.11)
            ╲                         ╱
             ╲     ███████████      ╱
              ╲    █ obstacle █    ╱      straight line is blocked
               ╲   ███████████   ╱        → the cube must go around / over
                ╲  (0.43,-0.10)  ╱
                 ● ─ ● ─ ● ─ ● ─            waypoints found by the RRT
```

The robot base never moves. Only the **joints** move (1 chest + 2 head + 6 per arm = 15).
"Moving the cube" means changing the joint configuration `q` so that both hands, still on the hooks, carry it.

## Full pipeline

```
 ┌──────────────────────────── Part I: inverse geometry ────────────────────────────┐
 │                                                                                  │
 │   CUBE_PLACEMENT ──▶ computeqgrasppose ──▶ q0   (robot holding cube at start)    │
 │   CUBE_PLACEMENT_TARGET ──▶ computeqgrasppose ──▶ qe  (robot holding cube at goal)│
 │                                                                                  │
 └──────────────────────────────────────┬───────────────────────────────────────────┘
                                        │
                                        ▼
 ┌──────────────────────────── Part II: motion planning ────────────────────────────┐
 │                                                                                  │
 │   computepath(q0, qe, cube_start, cube_goal)                                     │
 │        │                                                                         │
 │        │   RRT loop (in CUBE space, 3D positions)                                │
 │        │   ┌────────────────────────────────────────────────────────────┐        │
 │        ├──▶│ RAND_CUBE       random valid cube spot (+ its grasp q)     │        │
 │        │   │ NEAREST_VERTEX  closest tree node to that spot             │        │
 │        │   │ NEW_CONF        carry cube a small step toward it (IK)     │        │
 │        │   │ ADD_EDGE...     add the new node to the tree               │        │
 │        │   │ VALID_EDGE      can we carry it straight to the goal?      │        │
 │        │   └──────────────┬─────────────────────────────────────────────┘        │
 │        │                  │ yes                                                  │
 │        ▼                  ▼                                                      │
 │   getpath(G) ──▶ [q0, q1, q2, ..., qe]   list of configurations                  │
 │                                                                                  │
 └──────────────────────────────────────┬───────────────────────────────────────────┘
                                        ▼
                         displaypath ──▶ animation in meshcat
```

---

## Part I: `inverse_geometry.py`

### `computeqgrasppose(robot, qcurrent, cube, cubetarget, viz=None)`

**Goal:** given a cube placement, find a configuration `q` where the left hand is on the cube's left hook and the right hand is on its right hook.

**Returns:** `(q, success)`. `success` is `True` only if both hands reached their hooks, there is no collision, and the joint limits are respected.

```
        LEFT_HOOK ●──[ cube ]──● RIGHT_HOOK
                  ▲            ▲
            left hand      right hand
            must go here   must go here
```

**Algorithm:** iterative inverse kinematics with two prioritised tasks, the same structure as the tool + gaze loop in tutorial 3.

```
q = qcurrent
repeat (max 1000 times):
    1. forward kinematics       → where are both hands now?          (oMhandL, oMhandR)
    2. 6D error per hand        → nu = log( oMhand⁻¹ · oMhook )        (position + rotation)
    3. Jacobian per hand        → J  (6 × 15), in the hand's LOCAL frame
    4. stop if both errors < EPSILON
    5. priority 1, left hand    → vq  = pinv(JL) · nuL
    6. priority 2, right hand   → vq += pinv(JR · P) · (nuR − JR · vq)
                                  where P = I − pinv(JL)·JL   (null space of task 1)
    7. integrate + clamp        → q = integrate(q, vq·DT), then projecttojointlimits
success = errors small AND no collision
```

**Key points:**

- **Why both hands interact:** they share `CHEST_JOINT0`, so they can't be solved separately and added. The null-space projector `P` lets the right hand use only motions that don't disturb the left hand.

  ```
              chest (shared)
             /              \
    left arm (6)          right arm (6)
  ```

- **Why `pin.LOCAL`:** `log(oMhand⁻¹ · oMhook)` is the hook seen from the hand, so the error is written in the hand's own axes. The Jacobian must use the same axes. Using `LOCAL_WORLD_ALIGNED` with this error makes the solver diverge (tested: errors of 1.4 to 3.3, plus collisions).

- **Why no minus sign:** the `log` error already points from the hand toward the hook. In tutorial 3 the error was `hand − goal` (the opposite direction), which needed `−pinv(J)`.

---

## Part II: `path.py`

### Why not interpolate `q0 → qe` directly?

```
 q0 (holding)                 qe (holding)
      ●───────────────────────────●
               ▲
     halfway: (q0 + qe)/2  → the hands drift off the hooks ❌
               and the arms may pass through the obstacle ❌
```

A straight line in joint space does not keep the grasp. So we interpolate the **cube** instead, and re-solve IK at every small step ("path projection").

### Tree structure

Each node of the RRT tree `G` stores four things:

```
G[i] = (parent_index, q, cube_placement, segment)

index 0: (None, q0,  cube_start, [])     ← root, no parent
index 1: (0,    q1,  cube1, [...])       ← grew from node 0
index 2: (1,    q2,  cube2, [...])       ← grew from node 1
index 3: (0,    q3,  cube3, [...])       ← another branch from node 0
```

`segment` is the list of small IK steps from the parent to this node, so the final path is fine-grained rather than just jumping between nodes.

`getpath(G)` follows the parents backwards from the goal until reaching `None`, then concatenates the segments in order (details below).

### One RRT iteration at a glance

Each function has one small job. One iteration of the loop chains them like this:

```
 RAND_CUBE        pick a random reachable spot for the cube           ✕
      │
 NEAREST_VERTEX   which tree node is closest to ✕?                ●2 ··· ✕
      │
 NEW_CONF         cut the distance to ≤ 10 cm, carry the cube    ●2 ──◆ ··· ✕
      │           there in 1 cm steps (projectpath)
      │
 ADD_EDGE_...     store ◆ in the tree, parent = 2                 ●2 ──●5
      │
 VALID_EDGE       from ●5, can the cube go straight to the goal?  ●5 ──────■ ?
      │
      ├── no  → next iteration
      └── yes → add the goal node, getpath(G) → path ✅
```

---

### Helpers: `distance`, `lerp`, `lerpcube`, `nsteps`

| Function | What it returns |
|---|---|
| `distance(a, b)` | Euclidean distance `‖b − a‖`. Used on cube positions (3D, in metres) and on `q` vectors |
| `lerp(a, b, t)` | `a·(1−t) + b·t`: `t = 0` gives `a`, `t = 1` gives `b`, `t = 0.25` is a quarter of the way |
| `angle(cA, cB)` | rotation angle (rad) between the orientations of two cube placements, `‖log3(R_Aᵀ R_B)‖` |
| `lerpcube(cA, cB, t)` | a cube placement between `cA` and `cB`: position interpolated with `lerp`, **rotation interpolated too** (`R_A · exp3(t · log3(R_Aᵀ R_B))`, see Part 2.III) |
| `nsteps(cA, cB)` | number of steps so that each step moves the cube at most `STEP` (1 cm) **and** turns it at most `STEP_ROT` (3°), e.g. 5 cm → 5 steps, 30° turn → 10 steps |

---

### `RAND_CUBE()`: random reachable cube spot (II.a)

```python
p = np.array([uniform(*X_RANGE), uniform(*Y_RANGE), uniform(*Z_RANGE)])   # 1. random x, y, z
R = lerpcube(start, goal, uniform(0, 1)).rotation                       # 2. random rotation between start and goal
cube_rand = pin.SE3(R, p)                                               #    make a placement
q, success = computeqgrasppose(robot, robot.q0, cube, cube_rand)       # 3. IK
if success: return q, cube_rand                                        # 4. else try again
```

1. **Random position** inside a box above the table that covers the start, the goal, and the space above the obstacle.
2. **`pin.SE3(rotation, translation)`** is a **placement**: where an object is (3 numbers) plus how it is rotated (3×3 matrix). It's the 4×4 matrix `[R p; 0 1]` from tutorial 1. IK needs the full placement because the hook positions depend on both. The rotation is a random turn between the start's and the goal's (`cuberange`, set by `computepath`), so the tree can turn the cube on the way (Part 2.III). When start and goal have the same rotation, this is always that rotation.
3. **IK** checks that the robot can hold the cube there.
4. It **repeats until `success`**: hands on hooks, no collision, joint limits respected.

```
     z ▲   sampling box
       │  ┌───────────────────┐ 1.30
       │  │   ✕     ✕    ✕    │
       │  │ ✕   ███████   ✕   │
       │  │ ■   █ obs █     ■ │ 0.93 (table)
       └──┴───────────────────┴──▶ y
```

**The random spot is imaginary.** It doesn't move the real cube; it's only a **direction for the tree to grow toward**. That's why `computepath` keeps only the cube (`_, cube_rand = RAND_CUBE()`) and drops `q`: the tree computes its own `q`s step by step in `NEW_CONF`. IK is still run here so the tree never chases a spot that is impossible to reach.

---

### `NEAREST_VERTEX(G, cube_rand)`: choose where to grow from

It **only finds** the tree node whose cube is closest to `cube_rand`, and returns its **index**. It does not cut or move anything (cutting is done by `NEW_CONF`).

```
   tree:       ●0 start    ●1     ●2
   random:                              ✕
   distances:  0.42        0.25   0.11  → returns 2
```

- The distance is measured between **cube positions**: 3 numbers in metres, instead of 15 joint angles.
- The index is used to read that node's `q` and cube from `G`, and later as the **parent** of the new node.
- Growing from the closest node means short, likely-to-succeed steps, and it makes the tree spread into unexplored space.

---

### `projectpath(q_start, cube_start, cube_end)`: carry the cube keeping the grasp (II.b)

This is the core of the planner, shared by `NEW_CONF` and `VALID_EDGE`.

**Why "projection":** interpolating the **joints** between two grasp poses makes the in-between poses leave the set of "hands on the hooks" poses. Projecting means pushing every step back onto that set with IK.

```python
n = nsteps(cube_start, cube_end)                         # 1. number of 1 cm steps
for i in 1..n:
    c = lerpcube(cube_start, cube_end, i / n)            # 2. next cube spot on the line
    q, ok = computeqgrasppose(robot, q_prev, cube, c)    # 3. IK, starting from previous q
    if not ok: return segment, cube_prev, False          # 4. blocked → stop here
    segment.append(q); q_prev, cube_prev = q, c          # 5. keep it, continue
return segment, cube_prev, True                          # 6. reached the end
```

```
cube_start ●──○──○──○──○──● cube_end
              1  2  3  4  5          (t = 0.2, 0.4, … 1.0)
```

- **IK starts from the previous `q`.** The cube has only moved 1 cm, so the previous pose is almost right: IK converges fast and the arms move smoothly, with no sudden change of elbow pose.
- **Blocked halfway:**
  ```
  cube_start ●──✓──✓──✓──✗ · · ● cube_end
                       ↑   ↑ step 4: collision / unreachable
                       last good spot
  → segment = [q1, q2, q3], cube_reached = spot 3, success = False
  ```

| Returns | Meaning |
|---|---|
| `segment` | the valid poses along the way (`q_start` excluded) |
| `cube_reached` | where the cube got to: `cube_end`, or the last good spot |
| `success` | `True` if `cube_end` was reached |

---

### `NEW_CONF(q_near, cube_near, cube_rand, delta)`: grow the tree a bit

**Question it answers:** *how far can I get toward `cube_rand`, at most 10 cm?*

```python
d = distance(cube_near.translation, cube_rand.translation)
if d > delta:
    cube_end = lerpcube(cube_near, cube_rand, delta / d)            # 1. cut to delta
segment, cube_new, _ = projectpath(q_near, cube_near, cube_end)     # 2. carry the cube
return segment, cube_new                                            # 3. wherever we got
```

1. **Cut:** if `cube_rand` is 0.4 m away, `t = 0.1 / 0.4 = 0.25`, so it aims a quarter of the way, exactly 10 cm.
   ```
   ●near ────── ◆ · · · · · · · · · · · · · ✕ cube_rand
            |← 0.1 m →|←──── 0.3 m (ignored) ────→|
   ```
2. **Carry:** `projectpath` moves the cube there in 1 cm steps with IK.
3. **Partial progress is kept.** It ignores `success` (`_`): reaching 2 cm out of 10 is still a useful new node. If not even one step works, `segment` is empty and `computepath` skips this iteration.

**Why cut:** short steps are less likely to hit the obstacle, and the tree grows gradually instead of making long, risky branches.

---

### `ADD_EDGE_AND_VERTEX(G, parent, q, cube, segment)`: store the new node

```python
G += [(parent, q, cube, segment)]       # same as G.append(...)
```

| Part of the name | Stored as | Meaning |
|---|---|---|
| **VERTEX** | `q`, `cube` | the new robot pose and where the cube is |
| **EDGE** | `parent` | index of the node it grew from |
| (extra) | `segment` | the 1 cm IK steps along that edge |

```
G[0] ●                         G[0] ●
      ╲          add →               ╲
G[1]   ●                       G[1]   ●
                                       ╲  ← edge (parent = 1) + segment
                               G[2]     ●  ← new vertex
```

There's no separate edge list: **each node stores its parent**, and that is the edge. The new node always gets index `len(G) − 1`, which is why the goal node is added with parent `len(G) − 1`.

---

### `VALID_EDGE(q_near, cube_near, cube_goal)`: can I finish from here?

**Question it answers:** *can the cube be carried straight to the goal, all the way?*

```python
segment, _, success = projectpath(q_near, cube_near, cube_goal)
return success, segment
```

- **No cut:** it tries the full distance to the goal.
- **All or nothing:** it ignores `cube_reached` (`_`), so partial progress counts as failure.
- It returns `segment` so that, on success, those steps become the **last piece of the path**.

```
●new ──✓──✓──✓──✓──✓──✓──■ goal   → (True,  segment) ✅ done
●new ──✓──✓──✗ ███ obstacle        → (False, …)      keep searching
```

### `NEW_CONF` vs `VALID_EDGE`

| | `NEW_CONF` | `VALID_EDGE` |
|---|---|---|
| Question | how far toward `cube_rand`? | all the way to the **goal**? |
| Distance | cut to ≤ `DELTA` (0.1 m) | full |
| Partial progress | ✅ kept | ❌ failure |
| Returns | `(segment, cube_new)` | `(success, segment)` |
| Role | **explore**: small, cautious steps | **shortcut**: one bold attempt after each new node |

---

### `getpath(G)`: read the path backwards

Once the goal node is in the tree, start from it, follow the parents back to the root, then reverse.

```python
node = G[-1]                            # 1. the goal (last node added)
while node[0] is not None:              # 2. until the root (parent = None)
    segments.append(node[3])            #    keep the steps that led here
    node = G[node[0]]                   #    jump to the parent
path = [node[1]]                        # 3. root → qinit
for seg in reversed(segments):          # 4. segments in forward order
    path += seg
```

```
index:   0      1      2      3      4 (goal)
parent:  None   0      0      2      3

         ●0 ─── ●1          ← dead branch, never visited
          ╲
           ●2 ─── ●3 ─── ●4 goal

backwards:  4 → 3 → 2 → 0 → None     segments = [seg4, seg3, seg2]
reversed:   path = [qinit] + seg2 + seg3 + seg4
```

- **Why backwards:** each node knows its parent, not its children. From any node there is exactly **one** way back to the root, so walking back from the goal finds the unique chain, and dead branches are left out automatically.
- **Why segments:** nodes can be up to 10 cm of cube motion apart. The segments hold the 1 cm steps in between, so the path is smooth and the grasp is guaranteed all along.

---

### `computepath(qinit, qgoal, cubeplacementq0, cubeplacementqgoal)`: the planner (II.c)

```
1. try VALID_EDGE(start → goal) directly       → works? path done
2. G = [(None, qinit, cube_start, [])]
3. repeat up to K times:
       cube_rand  = goal (10% of the time) or RAND_CUBE()
       i_near     = NEAREST_VERTEX(G, cube_rand)
       segment, cube_new = NEW_CONF(G[i_near].q, G[i_near].cube, cube_rand)
       if nothing moved: continue
       ADD_EDGE_AND_VERTEX(G, i_near, segment[-1], cube_new, segment)
       ok, segment = VALID_EDGE(new node → goal)
       if ok: add goal node, path = getpath(G), stop
4. blend the end of the path onto qgoal
5. return path   (or [qinit, qgoal] if no path was found)
```

```
 iteration 1        iteration 5             iteration 15
   ●                  ●─●                     ●─●─●
                      │                       │     ╲
                      ●                       ●      ●──▶ ■ goal ✅
                                                 ███
```

The random spots pull the tree in different directions until one branch gets past the obstacle and `VALID_EDGE` can reach the goal.

**Details:**

- **Direct try first:** if nothing is in the way, no tree is needed.
- **Goal bias (`GOAL_BIAS = 0.1`):** 10% of the time the goal itself is the random spot, which pulls the tree toward it.
- **Final blend onto `qgoal`:** IK can reach the goal cube with an equivalent but slightly different grasp (another chest angle). The last steps blend toward `qgoal`, re-projecting each blended `q` onto the grasp, so the path ends exactly on `qgoal` with no jump.
- **`robot` and `cube`:** `computepath` doesn't receive them, so they are module-level variables set in `__main__`, or created automatically on first use if `path.py` is imported.

**Parameters** (top of `path.py`):

| Name | Value | Meaning |
|---|---|---|
| `K` | 1000 | max RRT iterations |
| `DELTA` | 0.1 m | max cube move per new node |
| `STEP` | 0.01 m | interpolation step inside `projectpath` |
| `STEP_ROT` | 3° | rotation interpolation step inside `projectpath` |
| `GOAL_BIAS` | 0.1 | probability of aiming at the goal |
| `OBSTACLE_MARGIN` | 0.03 m | clearance kept between the obstacle and the cube / robot (Part 2.III) |
| `FUNNEL_SLOPE` | 0.25 | how fast the margin shrinks near the start / goal (Part 2.III) |
| `X_RANGE`, `Y_RANGE`, `Z_RANGE` | see file | sampling box for `RAND_CUBE` |

---

### `displaypath(robot, path, dt, viz)`

Shows each configuration in meshcat with a pause of `dt` seconds (`0.05` gives a smooth animation). It moves only the robot; the cube mesh stays at its start placement.


---

# Part 2: Dynamics

Part 1 gave a list of configurations `[q0, q1, …, qe]`. That has no notion of time, and it has only been checked in Pinocchio, where nothing has mass. Part 2 makes the robot do it in PyBullet, a physics simulator: there is gravity, the cube has mass, and it is held only by friction.

## Full pipeline

```
 path = computepath(...)          list of configurations (Part 1)
        │
        ▼
 maketraj(path, robot)            add time: q(t), v(t), a(t) for t in [0, T]  (trajectory.py)
        │
        ▼
 every DT = 1 ms:
   q, v  = sim.getpybulletstate()           read the real robot state
   tau   = controllaw(...)                  compute joint torques
   sim.step(tau)                            simulate 1 ms
```

---

## Part 2.I: `maketraj(path, robot)`, from a path to a trajectory (`trajectory.py`)

**Goal:** a function of time that gives, at any `t`, the configuration the robot should be in, plus the velocity and acceleration it should have. Returns `(q_of_t, vq_of_t, vvq_of_t, T)`.

The trajectory is **one Bezier curve** whose 30 control points ("magnets") `P` are **chosen by optimisation** to follow the path as closely as possible (level 1).

### Step 1: a time stamp for each path point

`pathphases`: each configuration `q_i` gets a progress `s_i ∈ [0, 1]` = joint-space distance travelled so far / total length. Equal distances get equal time, so the speed is roughly constant.

### Step 2: the curve is linear in its control points

A Bezier curve is a weighted sum of its control points, `B(s) = Σ_j b_j(s) P_j`, with Bernstein weights `b_j(s) = C(n,j) (1−s)^(n−j) s^j` (`weights`). So for all path points at once: `B(s_i) = A[i] · P`, where `A` is a matrix of weights. The fitting error `‖A·P − Q‖²` is therefore **quadratic** in `P`: a bowl with a single lowest point.

### Step 3: start and stop at rest (equality constraints)

The start of a Bezier curve depends only on its first control points:

| At t = 0 | Depends on | Zero when |
|---|---|---|
| position | P₀ | always `q0` |
| velocity | P₁ − P₀ | P₀ = P₁ |
| acceleration | P₂ − 2P₁ + P₀ | P₀ = P₁ = P₂ |

So `P₀ = P₁ = P₂ = q0` and `Pₙ₋₂ = Pₙ₋₁ = Pₙ = qe` are **fixed**. Their contribution is moved to the right-hand side (`rest = Q − A_fixed · P_fixed`), leaving only the middle control points as unknowns. The robot starts and stops at rest, with no torque jump.

### Step 4: smoothness term

Least squares alone made the 30 control points fight each other: values up to ±900 rad that cancel out, so the curve still looked right but the motion between samples was uncontrolled (and step 6 computed a 65,000 s duration). A small penalty on bends between neighbouring control points fixes it:

```
cost = ‖A·P − Q‖²  +  w · Σ_j ‖P_{j+1} − 2P_j + P_{j−1}‖²      (w = 1e-5, scaled by the number of points)
```

Still quadratic; implemented by stacking the smoothness rows under the fitting rows.

### Step 5: joint limits (inequality constraints): the QP

`q_min ≤ P ≤ q_max` for every free control point. A Bezier curve stays inside the **convex hull** of its control points, so this guarantees the **whole curve** respects the joint limits. Least squares cannot handle inequalities, so the problem is solved with `quadprog` (in `requirements.txt`), one small QP per joint (the joints are independent; `H` is shared):

```
min ½ xᵀHx − gᵀx   s.t.  q_min ≤ x ≤ q_max,     H = lhsᵀ lhs,  g = lhsᵀ rhs
```

On the default path no limit is active (the QP equals the least-squares answer to 1e-7). With an artificially tightened limit, least squares put a control point 0.39 rad outside it; the QP put it exactly on the limit with the same fit (0.0801 → 0.0802 rad).

### Step 6: the duration `T` from velocity / acceleration limits

The shape is solved on `[0, 1]`, then stretched to `[0, T]`: velocities scale with `1/T`, accelerations with `1/T²`. So the shortest safe duration is

```
T = max( T_MIN,  max|v₁| / VMAX,  √(max|a₁| / AMAX) )      VMAX = 0.5 rad/s, AMAX = 1 rad/s²
```

with `v₁`, `a₁` measured on 2000 samples of the `[0, 1]` curve (`mintime`). The convex-hull bound on the derivative control points would be a strict guarantee, but with 30 control points it was 5–15× too conservative. Solving the shape first and choosing `T` afterwards also avoids the non-linearity the lab mentions (velocity ∝ 1/T and acceleration ∝ 1/T² cannot both be linear constraints if `T` is a QP variable).

### Results

| | Level 0 (path points as control points, `T = 8 s` guessed) | Level 1 |
|---|---|---|
| max distance from the path | 0.318 rad | **0.080 rad** |
| joint limits | not guaranteed | guaranteed (convex hull) |
| `T` | guessed | computed: 9.8 s on the default path, 10–14 s on the noisy ones |
| short paths (e.g. `[qinit, qgoal]`) | fine | fine (smoothness keeps the control points on a straight line instead of 0) |

**`bezier.py` bug:** the original file treated a list of `n+1` points as a degree `n−1` curve (it dropped a control point and got the derivatives wrong). The course fixed it upstream (commit `d0b5f79`, "Fix Bezier degree off-by-one"), and I merged that fix.

---

## Part 2.II: `controllaw`, from a trajectory to torques

The final torque has three parts:

```
tau = M·aq + h                    (1) inverse dynamics: follow the trajectory
    + JLᵀ·fL + JRᵀ·fR             (2) squeeze: grip the cube by friction
    + JLᵀ·f_up + JRᵀ·f_up         (3) feedforward: carry the weight the model doesn't know about
```

| Term | Direction | Job | Without it |
|---|---|---|---|
| (1) inverse dynamics + PD | follows `q(t)` | moves the arms along the planned path | nothing moves; the arms fall under gravity |
| (2) squeeze, 30 N per hand | sideways, into the cube | friction stops the cube slipping out | the cube stays on the table |
| (3) feedforward, ≈ 20 N per hand | straight up | holds the hands up against the extra weight | the arms sag ~3 cm and the cube scrapes the obstacle |

### Key tool: `Jᵀ · f` turns a hand force into joint torques

The Jacobian maps joint velocities to hand velocity: `v_hand = J · q̇`. The power the hand puts into the world must equal the power the joints put in:

```
f · v_hand  =  f · (J q̇)  =  (Jᵀ f) · q̇      →      tau = Jᵀ f
```

So to make a hand push with force `f`, add `Jᵀ f` to the torques. Terms (2) and (3) both use this; only `f` differs.

`f` is 6D (force xyz + torque xyz) because `J` has 6 rows. Here the torque part is always 0.

---

### (1) Inverse dynamics + PD

```python
aq  = aq_ref + Kp * (q_ref - q) + Kv * (vq_ref - vq)    # desired acceleration
M   = pin.crba(robot.model, robot.data, q)              # mass matrix
h   = pin.nle(robot.model, robot.data, q, vq)           # gravity + Coriolis
tau = M @ aq + h
```

- **`aq`**: "accelerate as the trajectory says, plus a correction": the further behind the robot is (`q_ref − q`), the harder it accelerates back. `Kp = 300` and `Kv = 2√Kp` (critical damping, so no overshoot), as the lab suggests.
- **`M @ aq + h`**: the torque the robot dynamics need to get exactly that acceleration. `h` cancels gravity, so the PD term only has to correct errors.

**Limitation: this is only as good as the model.** `M` and `h` come from **Pinocchio's** model. Any mass that is in PyBullet but not in Pinocchio is not compensated; the PD term only pushes back after the arm has already drifted.

### Why the model is wrong: masses PyBullet adds

When PyBullet loads the URDFs it prints `No inertial data for link, using mass=1`. Links that have no `<inertial>` tag get a **default 1 kg** in PyBullet, but **0 kg** in Pinocchio:

| Link | Where | PyBullet | Pinocchio | Effect |
|---|---|---|---|---|
| `LARM_EFF_Link`, `RARM_EFF_Link` | robot hand frames | 1 kg each | 0 kg | the hands carry an extra 1 kg nobody compensates, so they sag and tilt |
| `LARM_HOOK_Link`, `RARM_HOOK_Link` | cube hook frames | 1 kg each | not part of the robot | the cube weighs **2.14 kg** (0.14 + 2 × 1), not 0.14 kg |
| `base_link` | robot body | 1 kg | 0 kg | none (the body rests on the floor) |

How it showed up: holding still at `q0` with the cube removed, the joints still drifted **0.12 rad** (≈ 7°, mostly the wrists), and the cube was carried **~3 cm lower** than planned.

These numbers come from how the lab's simulator loads the files, not from the real robot. I did not change the provided setup; the controller compensates for it (term 3).

---

### (2) Squeeze: grip by friction

```python
d  = (pR - pL) / np.linalg.norm(pR - pL)     # unit vector from left hand to right hand
fL = np.hstack([ F_GRIP * d, np.zeros(3)])   # left hand pushes right
fR = np.hstack([-F_GRIP * d, np.zeros(3)])   # right hand pushes left
tau += JL.T @ fL + JR.T @ fR
```

```
          friction ↑ 10.5 N        friction ↑ 10.5 N
  left hand ▌──▶ [   cube   ] ◀──▐ right hand
            squeeze 30 N   ↓    squeeze 30 N
                       weight 21 N
```

The cube is held only by friction, and the friction can be at most `μ × squeeze`:

```
needed:  2 · μ · F_GRIP ≥ m · g
         2 · 1.0 · F    ≥ 2.14 × 9.81 = 21 N   →   F ≥ 10.5 N per hand
```

- 20 N was too close: tilted hands touch on an edge and grip less, and moving sideways needs extra friction (`m·a`). The cube did not lift.
- **30 N** leaves a margin, and the cube lifts.

**The squeeze cannot lift the cube.** The two forces are equal and opposite (+30 N and −30 N), so they add up to **zero**. They only press the cube between the hands; they cannot move it anywhere.

---

### (3) Feedforward: carry the weight the model doesn't know about

```python
f_up = np.array([0., 0., (1.0 + 2.14 / 2) * 9.81, 0., 0., 0.])   # ≈ 20 N up
tau += JL.T @ f_up + JR.T @ f_up
```

**Why it's needed (Newton's third law).** Friction pushes the cube **up** 10.5 N per hand, so the cube pushes each hand **down** 10.5 N. Each hand also carries its hidden 1 kg:

```
                 f_up ↑ ≈ 20 N   (from the arm joints: Jᵀ · f_up)
                ┌─────────┐
                │  hand   │
                └─────────┘
       cube's reaction ↓ 10.5 N  +  hidden 1 kg ↓ 9.8 N
```

Term (1) knows nothing about these 20 N. Without `f_up`, only the PD term pushes back, and only after the hand has dropped. That drop was about 3 cm, which was exactly the planned clearance over the obstacle.

**Analogy:** carrying a box between your palms, the squeeze stops the box sliding out, but your arm muscles still have to hold your hands up. Squeezing hard with relaxed arms means the box stays in your palms while your arms drop.

| | Squeeze `F_GRIP` | Upward force `f_up` |
|---|---|---|
| Direction | sideways, opposite on each hand | up, same on both hands |
| Sum over both hands | 0 | ≈ 41 N up |
| Job | create friction, so the cube doesn't slip | carry the weight, so the arms don't sag |
| Failure without it | the cube slips out | the arms drop with the cube |

**Feedforward vs feedback:** the PD term is *feedback*: it reacts after an error appears. `f_up` is *feedforward*: the load is known in advance, so the force is applied before any error appears. Real robots do the same when carrying a known payload.

**Why `LOCAL_WORLD_ALIGNED` here:** gravity points along the **world's** z axis. With `LOCAL_WORLD_ALIGNED`, `[0, 0, +20]` means "up" whatever the hand's orientation. With `pin.LOCAL` it would mean the hand's own z axis, which tilts with the wrist. *The frame of the Jacobian must match the frame the force is written in.* (Part 1 is the opposite case: the error `log(oMhand⁻¹ · oMhook)` is in the hand's own axes, so it needs `pin.LOCAL`.)

**Alternative (same idea, different place):** instead of adding a force, the missing point masses can be added to Pinocchio's model once (`robot.model.inertias[...] += pin.Inertia(...)`). `pin.nle` and `pin.crba` then include them automatically, so inverse dynamics handles the load, and the extra inertia when accelerating is included too.

---

### Results

Before the feedforward (squeeze 30 N, no `f_up`), the cube position in PyBullet every 0.5 s:

```
t=0.5  z=0.929   y=-0.305    ← start, on the table
t=2.0  z=1.049   y=-0.347    ← lifted
t=4.0  z=1.057   y=-0.118    ← crossing the obstacle: bottom at 1.007, obstacle top at 1.00
t=6.0  z=1.005   y=+0.097    ← lowering
t=8.0  z=0.926   y=+0.102    ← placed. final (0.403, 0.102, 0.926), target (0.40, 0.11, 0.93): about 1 cm
```

It reached the target, but the cube **touched the obstacle** (clearance ≤ 0.8 cm, one sample at −0.1 cm), because the arms sagged about 3 cm below the planned height (~1.08 m).

After adding `f_up`, the cube clears the obstacle (checked visually in the PyBullet GUI) and still reaches the target.

### Tuning guide

| Symptom | Change |
|---|---|
| cube slides out of the hands | increase `F_GRIP` |
| arms sag / cube too low over the obstacle | check the feedforward masses in `f_up` |
| hands shake / cube jitters | lower `F_GRIP` |
| robot lags behind the reference | lower `VMAX` / `AMAX` in `trajectory.py` (`T` gets longer, motion slower) |

### Possible improvements

- **Sampling box built from the actual start and goal** instead of fixed `X_RANGE` / `Y_RANGE` (fixes the one remaining failure, see Part 2.III).
- **Planning time cap**, so an impossible query gives up in seconds instead of minutes.
- The 6D hook spring was tried and removed (see the experiment section below).

---

## Part 2.III: Robustness testing and the obstacle margin

### How the tests were run

Each trial runs the whole pipeline headless (IK → `computepath` → `maketraj` → PyBullet, plus a 1 s hold at the end) and records: whether IK and the planner succeed, the closest distance of the **cube** and of the **robot** to the obstacle, and the final position and angle error. Success means ending within 3 cm and 10° of the target.

Noise: start and target moved by up to ±5 cm in x and y, some cases also rotated about z.

### Finding 1: many noisy placements cannot be grasped at all

With ±5 cm of noise, **IK failed in 6 of 10 trials**. In every failure the hands reached the hooks (error < 1 mm); what failed was the collision check: a **wrist or upper arm hit the obstacle**. The hands hold the cube on its ±y faces, so moving the cube toward the wall pushes a wrist into it. 30 random restarts per case found no other valid arm shape. Only **29%** of ±5 cm noisy placements are graspable.

So these failures are not bugs: there is no valid grasp there. All later tests use only graspable placements.

### Finding 2: the cube touched the obstacle

On graspable placements everything reached the target, but in the default case and seed 8 the cube **touched** the obstacle (clearance −0.0 cm). Measuring the clearance at each stage of the pipeline on the same path:

| Stage | Cube–obstacle clearance |
|---|---|
| planned path | +0.24 cm |
| trajectory `q(t)` (smoothing) | −0.08 cm |
| PyBullet | −0.01 cm |

The planner accepted any pose that does not *touch* the obstacle, so it planned 2 mm above it; trajectory smoothing and tracking errors used up those 2 mm. (The weight was **not** the cause here: the measured sag at the closest point was ≈ 0 mm.)

**Fix 1: a clearance margin in the planner.** In `projectpath`, a 1 cm step is now rejected if IK fails **or** the clearance is below a margin (3 cm), using `pin.computeDistance` on the obstacle's collision pairs. Every planner function goes through `projectpath`, so the whole RRT keeps the margin without other changes.

### Finding 3: the robot's hand hit the obstacle (seed 8)

With the cube margin, seed 8 still dropped the cube while lowering it onto the target. Logging **every** contact of the robot showed the **right hand (`RARM_JOINT5_Link`) hitting the obstacle** at t = 9.4 s; the wall pushed the hand (10 → 33 N), the grip faded (30 → 13 N) and the cube fell. The margin only protected the cube; robot links were only checked for actual collision.

**Fix 2: margin for the robot links too, as a "funnel".** `obstacleclearance(q, cube)` returns the smallest distance between the obstacle and anything (cube or any of the 40 robot link geometries). But at the start and goal poses a wrist already sits 0.1–3.7 cm from the wall, so one global margin would have to be tiny. Instead, the required clearance depends on where the cube is:

```
margin(c) = min( 3 cm,  start clearance + 0.25·|c − start|,  goal clearance + 0.25·|c − goal| )

   3 cm ─────────────────────────────
        ╲                         ╱
 start   ●                       ●   goal        (allowed close only near the endpoints)
```

### Results with the funnel margin (9 graspable cases)

| | Before the margin | After |
|---|---|---|
| Cases reaching the target | 8/9 | **9/9** |
| Cube–obstacle clearance | −0.0 to 8.4 cm | **+2.7 to 8.0 cm** |
| Robot closest approach | not measured (seed 8 hit) | equals the goal / start pose's own clearance |
| Planning time | 11–58 s | 10–236 s (slower: more steps are rejected) |

### Finding 4: rotated targets failed: the planner could not turn the cube

Targets rotated by **−15°, −30°, −45° and −60°** (all graspable) **failed in the planner**: no path after ~8 min, then the `[qinit, qgoal]` fallback (a straight joint-space jump; the cube ended 31–34 cm off).

**Why.** The original planner searched over cube **position** only: `lerpcube` kept the start rotation and `RAND_CUBE` used the config's rotation, so every node of the tree had the cube at 0°. Only the final blend onto `qgoal` could turn it, at the very end. That fails for two measured reasons:

| Pose at the target spot | Robot clearance to the wall | Biggest joint change from the 0° pose |
|---|---|---|
| cube at 0° (where the sliding path arrives) | **0.2 cm** | n/a |
| goal pose, cube at −15° / −30° / −45° / −60° | 2.3 / 4.7 / 2.5 / 1.6 cm | 22° / 45° / 67° / 87° |

1. The 0° approach is 0.2 cm from the wall, below the margin the funnel requires near this goal, so the tree never even reaches the target spot.
2. Even without the margin, turning at the end means reshaping both arms in one jump (up to 87° on one joint), with no collision checks in between.

The hands cannot turn the cube on their own: they hold opposite faces, so turning the cube means both hands travel around it. Checked: the last wrist joint's axis is vertical but passes 14.1 cm from the cube centre, so turning a wrist swings the hand around the wrist, not around the cube. The whole closed chain (both arms + chest) must move together, which is what IK provides at each step.

**Fix 3: turn the cube during the search, not after it.**

| Change in `path.py` | Code |
|---|---|
| `lerpcube` interpolates rotation as well as position | `R = R_A · exp3(t · log3(R_Aᵀ R_B))` |
| `nsteps` counts degrees as well as cm | `max(distance / STEP, angle / STEP_ROT)`, `STEP_ROT = 3°` |
| `RAND_CUBE` samples a rotation between the start's and the goal's | `lerpcube(start, goal, random t).rotation` |
| `computepath` passes its own start / goal to `RAND_CUBE` (not `config`'s) | `cuberange = (cubeplacementq0, cubeplacementqgoal)` |

The planner does not need to decide **where** to turn: the tree keeps whichever turning branches are collision-free and respect the margin. For the −30° target, the found path turned the cube mostly **while lifting, in free space** (−27° before reaching the wall), partly turned back while crossing the wall (RRT paths are valid, not optimal), and finished the turn while lowering.

Positive target rotations (+15° to +90°) and ±90° are **not graspable** at all (the right arm hits the obstacle, or the arms collide): no planner can reach them.

### Results with the rotation-aware planner (21 cases)

| Set | What it tests | Before | After |
|---|---|---|---|
| Rotated targets | default positions, target turned −15° to −60° | 0/4 | **4/4** (planned in 8–54 s) |
| Regression | default + 8 position-noise cases | 9/9 | **9/9** (planning 12–68 s, was 10–236 s) |
| Position + rotation noise | ±5 cm, starts rotated −45° to +26°, turns up to −53° | not tested | **7/8** |
| **Total** | | | **20/21** |

In every successful case the cube ends within **0.1 cm and 1°** of the target, keeps **2.6–5.8 cm** from the obstacle, and stays in the grip (hand-to-hook error ≤ 1.7 mm / 2.2° while carrying; the largest is the −60° turn).

### Finding 5: the one failure: a start outside the sampling box

Mixed case 7 (start (0.281, −0.330) at −25°, target (0.444, +0.100) at −38°) found no path after 345 s. Diagnosis with 300 iterations, same seed:

| | `X_RANGE` = (0.30, 0.50) (fixed) | `X_RANGE` = (0.25, 0.50) |
|---|---|---|
| path found | ❌ (109 s) | ✅ **in 28 s** |
| closest the tree got to the goal | 43.8 cm | 16.7 cm |

The start (x = 0.281) is **outside** the fixed sampling box, so every random sample pulls the cube along +x, where the funnel margin rejects the first steps; the escape direction (away from the wall, −x) is never sampled, and the tree barely grows. The fixed box was tuned around the default placements. Planned fix: build the sampling box from the actual start and goal.

---

## Experiment: hand-to-hook spring (tried and removed)

Kept here for review; the code is in git commit `94434a9` (`git show 94434a9 -- control.py`).

### Why it was tried

Seed 8 dropped the cube, and in the PyBullet window the hands looked **misaligned** with the cube faces. The idea: the controller never looks at the cube, so add a term that pulls each hand onto its hook, in **position and angle**, using the cube's real pose.

### What it did

**Step 1, measure** (`hookerrors`): read the cube pose from PyBullet, move Pinocchio's cube there, and compute each hand's 6D error to its hook with the same formula as IK, `nu = log(oMhand⁻¹ · oMhook)`. Checked: 0.3 mm / 0.1° at the grasp pose, 10 mm when the cube is moved 1 cm, 5° when it is turned 5°.

**Step 2, apply:** a spring in each hand's own frame, so with `pin.LOCAL` Jacobians:

```python
K6 = [K_POS]*3 + [K_ROT]*3          # 300 N/m, 10 Nm/rad
tau += JL_localᵀ @ (K6 * nuL) + JR_localᵀ @ (K6 * nuR)
```

No damping term: damping the hand's absolute velocity would brake the planned motion itself, and the joint PD (`Kv`) already damps.

### What the measurements showed

1. With the spring, seed 8 **still failed**. Logging the hand-to-hook error showed the hands were **perfectly aligned** (≤ 0.6°, ≤ 0.4 mm) until t = 9.25 s, then everything went wrong in half a second: the real cause was the **hand hitting the obstacle** (Finding 3), which a spring cannot fix. The misalignment in the window was a consequence, seen after the drop.
2. After the funnel margin, the 9 cases were run **with and without** the spring, on identical paths:

| | Spring off | Spring on |
|---|---|---|
| Cases passed | 9/9 | 9/9 |
| Max hand-to-hook error while carrying | 0.3–0.5 mm, 0.2–1.0° | 0.3–0.5 mm, 0.2–1.0° |

### Decision

Removed: without it the hands already stay within 0.5 mm / 1° of the hooks, so it adds complexity with no measured benefit. Also, it reads the cube's **true pose from the simulator**, which a real robot would not have without a camera.

### Lesson

The fix was designed from what the failure **looked like** before measuring. Measuring first (hand alignment, and *all* robot contacts rather than only the cube's) would have pointed straight to the wall contact.

---

## How to run

```bash
# terminal 1: viewer server (leave running)
conda activate aro2026
meshcat-server            # then open http://127.0.0.1:7000/static/

# terminal 2
conda activate aro2026
python inverse_geometry.py   # Part I: grasp poses
python path.py               # Part II: planned path animation
python control.py            # Part 2: trajectory + control in PyBullet (opens the PyBullet GUI)
```

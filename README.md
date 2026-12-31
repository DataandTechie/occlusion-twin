# OcclusionTwin

**An RGB-only physical AI testbed for moving through a partially observed world.**

A camera observes a mobile planar robot, a goal, a moving obstacle and calibration
fiducials. The controller must infer metric position and obstacle velocity from
pixels, cope with temporary optical occlusion and calibration loss, select
physically reachable commands, and recover when its original plan becomes
unreliable. The simulated world is deliberately separated from the controller:
the latter has no access to true positions, true velocities, or visibility flags.

![Closed-loop simulation and replay evidence](benchmark/evidence.jpg)

## Run

Python 3.10+, NumPy, SciPy, Pillow and Matplotlib. No GPU, paid API, pretrained
weights or robot required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
occlusion-twin episode --scenario camera_dropout --mode belief --seed 40 --out out/episode
occlusion-twin benchmark --seeds 6 --start-seed 40 --out out/benchmark
occlusion-twin verify out/benchmark/paired-replay.json
occlusion-twin inspect out/benchmark/paired-replay.json --out out/inspector.html
python -m unittest discover -s tests -v
```

Open the generated `inspector.html` in a browser to scrub through paired
controller traces, inspect tracked position and obstacle uncertainty, and see
calibration failures, rejected actions and outcome at each time step. The viewer
is standalone and uses no network services.

The committed [benchmark](benchmark/metrics.json) and
[paired replay](benchmark/paired-replay.json) were generated from executable code.
A standalone [replay inspector](benchmark/inspector.html) is committed (download and open locally). The replay can also be regenerated offline:

```bash
occlusion-twin verify benchmark/paired-replay.json
occlusion-twin inspect benchmark/paired-replay.json --out out/inspector.html
```

## Architecture

```mermaid
flowchart LR
    P[Acceleration-limited simulator] --> C[Noisy projective RGB camera]
    C --> S[Chromaticity segmentation]
    S --> H[Four-point homography]
    H --> K{Held-out fiducial verified?}
    K -->|No| U[Calibration hold]
    K -->|Yes| B[Kalman belief update]
    B --> M[Multi-hypothesis obstacle prediction]
    M --> R[Receding-horizon candidate rollouts]
    R --> A{Admissible candidate?}
    A -->|Yes| V[Velocity command]
    A -->|No| E[Contingency escape or brake]
    U --> V
    E --> V
    V --> P
    B --> L[Decision log]
    R --> L
    L --> O[Offline replay verifier]
```

### 1. Computer vision

The renderer generates 320×240 RGB frames using a time-varying projective camera,
noise and illumination changes. The perception stage performs chromaticity
classification and connected-component segmentation. It finds four labeled
fiducials to recover a projective transformation from pixel to world coordinates.
A fifth **held-out** fiducial validates calibration independently; a missing
marker or excessive held-out error invalidates the frame.

Obstacle occlusion is represented by a synthetic optical mask, not removal of
the obstacle from the physical world. Measurements contain only positions
recovered from the RGB image. The controller never receives renderer state.

### 2. State estimation

Robot, obstacle and goal are tracked with independent constant-velocity Kalman
filters. Missing measurements increase covariance and track age. Innovation
gating rejects improbable measurements; the Joseph covariance update improves
numerical robustness. Prolonged dropouts permit re-acquisition.

### 3. Physical model and planning

The planar holonomic vehicle is a disk with acceleration and velocity limits.
A semi-implicit update applies a clipped change in velocity each 0.1 seconds.
The controller evaluates 77 candidate velocity commands over a 1.2-second
receding horizon, rejects workspace or clearance violations, and scores the
remaining candidates for goal progress and smoothness.

The belief-aware controller inflates collision margins based on predicted
uncertainty, considers stop-at-wall and reflected motion hypotheses, and
abstains on stale obstacle observations or calibration loss. When no full
rollout is admissible it compares short-horizon escape options against braking.
A contingency escape is not a certified safety guarantee.

Collision evaluation uses swept relative motion across each integration step,
rather than only checking discrete endpoint overlap.

### 4. Replay verifier

The evaluator records ground truth and observations separately. The verifier
re-runs the complete belief and planning loop **using only the recorded
perception measurements**, checks command vectors, state transitions, candidate
counts, timing and predicted clearance. An altered command fails verification.
This proves deterministic decision consistency for the logged inputs, not
data authenticity, mathematical collision freedom, or real hardware safety.

## Experimental design

The benchmark compares three controllers under the same paired seeds:

- **direct:** position-based visual servo with no obstacle avoidance.
- **point:** receding-horizon trajectory evaluation using point-estimate
  obstacle predictions and a fixed margin; no uncertainty inflation or
  calibration/occlusion holds.
- **belief:** predictive margins, verified calibration and staleness gates,
  wall-aware alternative forecasts, and contingency escape.

Four scenarios perturb the camera and dynamic environment: crossing obstacle,
prolonged optical occlusion, occlusion plus calibration dropout, and a turning
obstacle with a short dropout. The initial pilot used seed 21 to expose and
correct a braking failure; final results use disjoint seeds 40–45, six worlds
per scenario (72 total episodes).

| Controller | Collision-free goals | Collisions | Median minimum clearance | Median per-episode p50 CPU step |
| --- | ---: | ---: | ---: | ---: |
| Direct visual servo | 1/24 | 23/24 | −1.44 cm | 15.15 ms |
| Point-estimate MPC | 24/24 | 0/24 | 4.44 cm | 16.35 ms |
| Belief-aware MPC | 23/24 | 1/24 | 9.27 cm | 16.96 ms |

The belief controller roughly doubles median minimum clearance compared to
point-estimate MPC, but **does not improve completion or collision count** on
this benchmark; the point-estimate planner wins on those metrics. The belief
controller holds an average of seven steps per episode and sacrifices progress
under sensor dropout. In seed 43 (camera dropout), it collided very slightly
after reacquisition despite predicting admissible commands. The full
[failure replay](benchmark/failure-replay.json) is included as falsification
evidence. It can be reproduced with:

```bash
occlusion-twin episode --scenario camera_dropout --seed 43 --mode belief --out out/failure
occlusion-twin verify benchmark/failure-replay.json
```

This is a measured trade-off, not a universal improvement over point planning.
All timing measurements are from the local executor at 320×240; no hardware
real-time guarantee is implied.

![Measured benchmark comparison](benchmark/benchmark.png)

## Repository layout

| Module | Responsibility |
| --- | --- |
| `world.py` | acceleration-limited dynamics, projective camera, swept collision |
| `geometry.py` | homography, projection and geometry checks |
| `vision.py` | RGB marker detection and held-out calibration validation |
| `tracking.py` | state estimation and uncertainty propagation |
| `planning.py` | candidate rollouts, perception-health gate, fallback |
| `experiment.py` | paired simulation benchmark and trace records |
| `replay.py` | deterministic decision-consistency checks |
| `inspector.py` | portable interactive replay viewer |
| `cli.py` | command-line interface and benchmark visualization |

## Boundaries and next steps

This is an original synthesis of established robotics and CV methods, not a
world-first algorithm. Related work includes Fox, Burgard and Thrun's
[Dynamic Window Approach to Collision Avoidance](https://publications.ri.cmu.edu/the-dynamic-window-approach-to-collision-avoidance)
and classical visual servoing/state estimation. OcclusionTwin emphasizes an
inspectable complete RGB-to-control loop and deterministic replay rather than
a claim of algorithmic novelty.

The world is 2-D, markers are synthetic and known by color, there is one
dynamic obstacle, and the motion model is simplified. Belief inflation is a
heuristic envelope, **not a calibrated probability of collision**. The simulator
and planner share the same actuator model, and results cannot establish
real-world reliability. Unmodeled latency, occluders, other objects or control
errors can cause failure. Actual robot integration, real images, richer
multibody dynamics and independently validated safety systems remain future work.

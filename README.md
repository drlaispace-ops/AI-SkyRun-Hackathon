# AI SkyRun — organizer kit

Grid-world RL hackathon kit: seeded forest MDP, A* oracle, reference tabular
Q-learning with potential-based shaping, an APF baseline, a `V(s)` visualiser, a
scoring harness on hidden seeds, and a student scaffold.

Pure Python + NumPy + Matplotlib. The core is **tabular** — no neural nets, no GPU.
A 3000-episode training run takes ~0.2 s; the full test suite ~11 s.

---

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

Verify: `python -c "import numpy, matplotlib; print('ok')"`

## Run

### Core

```bash
pytest                                        # 125 tests
pytest tests/test_invariants.py -v            # the six invariants alone

python -m scoring.precompute                  # L* + feasibility cache (offline)
python -m scoring.harness                     # leaderboard on HIDDEN seeds
python -m scoring.harness --public            # self-check on PUBLIC seeds
python -m agent.qlearning --seed 0 --trees 16 --episodes 3000
```

### Visualisation & demos

```bash
python -m viz.report                          # all figures + GIFs -> reports/
python -m viz.report --fast                   # skip the animations
python -m viz.training_film --seed 0          # mp4 + gif, one frame per 10 episodes
python -m viz.export_runs                     # train 10 maps -> reports/runs.json
python -m viz.build_lab                       # -> reports/lab.html (interactive)
```

### Experiments (wind & ablations)

```bash
python experiments/compare_wind.py --seed 0  # deterministic vs 5% wind gusts
python experiments/compare_wind.py --seed 0 --wind-prob 0.10
```

`training_film` needs `ffmpeg` for the MP4; pass `--no-gif` to skip the slow GIF.
`build_lab` inflates its data in-browser with `DecompressionStream`, so it needs a
2023-or-later browser.

Open `viz/field_scanner.html` in a browser for the Tier 0 APF demo. Its forest is
bit-identical to Python's (`tests/test_js_parity.py` enforces it; needs `node`).

## Layout

| Path | What |
|---|---|
| `env/` | `constants.py` (all geometry), `forest.py` (mulberry32), `occupancy.py` (the one collision test), `gridworld.py` (the MDP), `lidar.py` |
| `oracle/` | `astar.py` (L*, feasibility), `value_iteration.py` (navigation function, V*) |
| `agent/` | `shaping.py`, `qlearning.py` — the reference agent |
| `apf/` | `field.py`, `residual.py`, `compare.py`, `gain_sweep.py` — the discarded track, kept as a foil |
| `viz/` | figures, animations, Field Scanner, artifact builder |
| `scoring/` | `seeds.py`, `precompute.py`, `harness.py` |
| `scaffold/` | `starter.ipynb` (two `# TODO` holes), `README.md` (Ukrainian methodology) |
| `webots/` | `bridge.py` — policy→waypoint, no simulator import |
| `reports/` | generated: figures, GIFs, `facts.json`, `leaderboard.csv`, `report.md`, `artifact.html`, `runs.json`, `lab.html`, `training_seed0.mp4` |

## Read first

**For teams:**
- `scaffold/README.md` — RL concepts, the two invariants teams must respect
- `scaffold/GAMEPLAY_GUIDE.md` — diagnostic checklist, Tier 1–3 approaches, FAQ
- `scaffold/validate_team.py` — self-check on PUBLIC_SEEDS before final

**For organizers:**
- `CLAUDE.md` — the six correctness invariants and phase gating
- `LAUNCH.md` — pre-event checklist, merge-freeze, hidden seeds discipline
- `ORGANIZERS_GUIDE.md` — 3-day schedule, judging rubric, troubleshooting
- `reports/report.md` — validation summary: what was checked, what passed

## Not done

**Phase 7 (Webots) is not verified end-to-end** — Webots is not installed on this
machine. `webots/bridge.py` contains the policy→waypoint logic and is unit-tested
without importing the simulator; the 3D flight is rendered in Matplotlib instead.
Writing the `.wbt` world and the controller is the remaining work.

**Phase 8 (packaging)** — versions are not frozen and no local pip mirror exists.
Run `pip freeze > requirements.lock` only after a successful M4 dry-run.

Before the event: move `HIDDEN_SEEDS` out of `scoring/seeds.py` into a file that
is not distributed to teams.

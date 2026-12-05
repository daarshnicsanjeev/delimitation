# Delimitation Workspace Rules (`AGENTS.md`)

## 1. Multi-State Folder Convention
All code and state data MUST follow the shared-core, per-state layout:
- `core/parsers/` — State-agnostic parsers (e.g., Form 20 PDFs, Census tables, GIS shapefiles).
- `core/validators/` — State-agnostic validation checks and `pytest` suites.
- `core/simulator/` — State-agnostic delimitation / redistricting optimization engine.
- `states/<state_name>/` — State-specific configuration, data (`data/raw/`, `data/cleaned/`, `data/outputs/`), and Kaggle runner (`kaggle_job/`).
  - Every pipeline and simulator run for `<state_name>` MUST read its parameters from `states/<state_name>/config.yaml`.

## 2. Mandatory Local `pytest` Validation Gates
Before promoting any data to `states/<state_name>/data/cleaned/` or pushing any job to Kaggle, ALL 4 `pytest` validation gates MUST pass locally with zero failures:
1. **Form 20 Checksums:** Booth row sums MUST match Total Valid Votes, and candidate sums MUST match official constituency totals (0 discrepancy).
2. **GIS Topology:** 100% valid polygons (`is_valid == True`), single connected component for the mainland, and polygon area overlap less than `0.1%`.
3. **Census Join:** Joined polygon population MUST match the official 2011 Census total within `99.5%–100%`.
4. **Spatial Containment:** 100% of polling booths MUST map inside their known Assembly Constituency polygon.

## 3. Kaggle + Hugging Face Execution Loop Rules
- Push jobs via `kaggle kernels push -p states/<state_name>/kaggle_job/`.
- Poll status via `kaggle kernels status <kaggle_user>/<kernel_slug>` until completion or error.
- **Retry cap:** Maximum **5 retry attempts** per failing file or step; stop and report logs if a failure persists beyond 5 attempts.
- **Checkpointing:** Checkpoint intermediate state to the configured Hugging Face dataset (`hf_checkpoint_repo`) every **30–45 minutes** (`checkpoint_interval_minutes`) and resume from the latest checkpoint on restart.

## 4. Strict Human-in-the-Loop (HITL) Gate
- **NEVER** modify `states/<state_name>/config.yaml` soft-constraint weights (`district_split_penalty`, `compactness_weight`, `population_tolerance_pct`, etc.) or reservation rules (`womens_reservation_pct`, etc.) based on scraped news or automated heuristics without **explicit user approval**.

# chromodyn

`chromodyn` is a modular toolkit for chromatin-dynamics simulations built on top of [OpenMM](http://openmm.org/). It drives coarse-grained polymer simulations of chromosomes whose interaction parameters are tuned against experimental Hi-C contact maps, and it ships an accompanying trajectory-analysis toolkit, following the maximum-entropy / energy-landscape approach of Zhang & Wolynes (*PNAS* 112.19, 2015: 6062–6067).

The package has two layers: a **simulation engine** (this document's Part 1) that builds, runs and checkpoints a chromatin polymer simulation in OpenMM, and an **analysis subpackage** (Part 2) that reads the resulting trajectories back out and computes structural, contact-based, and kinetic observables from them.

## Package layout

| Module | Layer | Responsibility |
|---|---|---|
| `config.py` | engine | Dataclass containers describing a run (`EngineConfig`, `PlatformConfig`, `InteractionParams`, `AdamConfig`) |
| `geometry.py` | engine | Starting-structure builders and chromatin sequence/annotation parsing (no OpenMM dependency) |
| `energy.py` | engine | Factory functions that build OpenMM force objects (the potential-energy terms) |
| `io_formats.py` | engine | Readers/writers for `.pdb`, `.xyz`, and streaming `.store` (HDF5) coordinate files |
| `engine.py` | engine | `ChromatinEngine` — the orchestrator that owns the OpenMM `System`/`Integrator`/`Context` and runs time integration |
| `optimizer.py` | engine | `AdamRefiner` — Adam/quasi-hyperbolic-Adam gradient refinement of Hi-C-derived interaction parameters |
| `maxent.py` | engine | `MaxEntRefiner` — inverse-covariance (maximum-entropy) refinement, an alternative to the Adam optimizer |
| `__init__.py` | engine | Public package exports and version |
| `_externals.py` | analysis | Lazy, optional-dependency shims (knot-theory / legacy-format backends) |
| `loader.py` | analysis | `LoaderMixin` — opens `.cndb`/`.ndb` trajectories and slices out coordinate frames |
| `shape.py` | analysis | `ShapeMixin` — single-chain shape/dynamics observables (Rg, MSD, chirality, structure factor...) |
| `contacts.py` | analysis | `ContactMixin` — in-silico Hi-C, insulation, cross-correlation, contact persistence/survival, voxel overlap |
| `radial.py` | analysis | `RadialMixin` — radial organisation relative to the nuclear/chromosome centre |
| `regions.py` | analysis | `RegionMixin` — per-ROI compartment, compaction and boundary order parameters |
| `landscape.py` | analysis | `LandscapeMixin` — reaction coordinates, PMFs, clustering and Markov-state models |
| `breakpoint_sv.py` | analysis | `SVMixin` — structural-variant / breakpoint-centric order parameters and fusion kinetics |

The dependency direction within the engine layer is one-way: `engine.py` calls into `geometry.py`, `energy.py`, and `io_formats.py`, but none of those three modules import `engine.py` or each other. `optimizer.py` and `maxent.py` are decoupled from the engine entirely — they only ever consume coordinate arrays and Hi-C matrices handed to them. The analysis layer is written as a set of independent mixin classes (`LoaderMixin`, `ShapeMixin`, `ContactMixin`, `RadialMixin`, `RegionMixin`, `LandscapeMixin`, `SVMixin`) meant to be combined into one class — see **Known issues**, item 4, for what's missing from this drop to make that combination work.

## Installation / dependencies

Engine layer: `numpy`, `pandas`, `scipy`, `h5py`, plus either the `openmm` package (≥ 7.7) or the legacy `simtk.openmm` namespace (`engine.py` falls back automatically).

Analysis layer: `numpy`, `pandas`, `scipy`, `h5py` for the core mixins; `scikit-learn` for clustering/PCA-based methods (`landscape.py`, `breakpoint_sv.py`); `matplotlib` only for the two plotting methods in `landscape.py` (`compare_pmf_convergence`, `pmf_convergence_metrics`); `umap-learn` optionally for `breakpoint_sv.embed_features` (falls back to PCA if absent). None of these optional imports are required at package import time — they're imported lazily inside the methods that need them.

## Quick start — running a simulation

```python
from chromodyn import ChromatinEngine, EngineConfig

eng = ChromatinEngine(EngineConfig(temperature=1.0, timestep=0.01))
eng.configure_platform("CUDA").set_output_dir("./")

coords = eng.seed_helix("seq_chr10")      # parses annotation file, builds a helical seed
eng.load_structure(coords, center=True)

eng.add_harmonic_backbone()
eng.add_softcore()
eng.add_lj_shell()
eng.add_builtin_type_affinity()

eng.open_trajectory("run1")
for block in range(1000):
    eng.advance(steps=100)
    eng.snapshot()
```

## Quick start — analyzing a trajectory

```python
# Illustrative: TrajectoryStudio itself is not part of this code drop (see Known issues, #4).
# It is expected to combine the mixins below into one object exposing read_frames/xyz.
from chromodyn.analysis import TrajectoryStudio

studio = TrajectoryStudio()
studio.load_cndb("run1_0.store")

xyz = studio.read_frames("run1_0.store", frames=(1, None, 1))
hic = studio.simulated_hic(xyz)
rg = studio.gyration_radius(xyz)
```

---

# Part 1 — Simulation engine

### `config.py`

Four dataclasses hold every knob that used to be passed around as loose keyword arguments:

- `EngineConfig` — timestep, collision rate, temperature, bond length, mass scale, verbosity, and a `blowup_threshold` used to detect and recover from an exploding simulation. `reduced_temperature()` converts the physical temperature into the engine's internal reduced units via the fixed constant `_KT_SCALE = 0.008314`.
- `PlatformConfig` — backend (`CUDA`/`OpenCL`/`CPU`), integrator kind, floating-point precision, device index, and optional periodic box.
- `InteractionParams` — shared `mu`/`rc`/`cutoff` defaults for the soft tanh crosslink potentials used throughout `energy.py`.
- `AdamConfig` — hyperparameters for `AdamRefiner`: learning rate, first/second moment decay, epsilon, iteration counter, an Adam "flavour" switch (`"classic"` vs. quasi-hyperbolic `"qh"`), and resume/checkpoint settings.

The module also defines `ANNOTATION_AFFINITY`, a placeholder pairwise-affinity table between chromatin annotation classes — currently empty rows, kept as reference data for the number of epigenetic states.

### `geometry.py`

Everything needed to go from a chromatin annotation sequence to a set of starting 3D coordinates, with zero OpenMM dependency:

- `read_sequence(path)` — parses a two-column `index type` annotation file into a per-bead label list and the distinct labels encountered.
- `random_sequence(n_beads)` — generates a random run of annotation codes.
- `helix(per_bead, is_ring)` — seeds a Rose-curve/spring-spiral starting geometry (the standard pre-relaxation seed).
- `straight_line(per_bead, spacing)` — trivial collinear layout.
- `random_walk(per_bead)` — a self-avoiding-ish freely jointed walk.
- `recenter(coords, mode)` — shifts coordinates to their centroid (`"mean"`) or into the positive octant (`"zero"`).
- `jitter(coords, amplitude)` — adds a tiny random perturbation so no two beads exactly coincide.

Each seed builder returns `(coords, chains)`, where a "chain map" entry is a `(first_bead, last_bead, is_ring)` triple — the shared representation the rest of the package uses to describe one or more chromosome chains.

### `energy.py`

A library of factory functions; each takes the OpenMM module handle plus bead count/physical parameters and returns a ready-to-add force object (bonded exclusions, if any, are returned alongside so the engine can register them centrally):

- `flat_bottom_well` — soft spherical wall that only engages past a given radius.
- `lj_shell` — Lennard-Jones confining shell; can size itself from a target bead density.
- `harmonic_backbone` — harmonic bonded springs along each chain (`_iter_backbone` walks consecutive bead pairs, closing rings where flagged).
- `bending_stiffness` — cosine angular potential enforcing chain stiffness.
- `softcore_repulsion` — capped Lennard-Jones-style excluded-volume repulsion that permits chain crossing above an energy cap.
- `type_to_type` — annotation-class-dependent attraction driven by a tabulated lambda (affinity) matrix read from file.
- `looping` — explicit attractive bonds between anchored loop pairs (e.g. CTCF/cohesin anchors).
- `custom_GSC` — sequence-distance-dependent attraction driven by an arbitrary tabulated profile file.
- `GSC_chromosome` — the analytic three-parameter (`g1`, `g2`, `g3`) genomic-distance potential ("GSC" homopolymer term).

### `io_formats.py`

Pure numpy/array I/O with no OpenMM dependency:

- `read_pdb(files, sequence_files=None)` — loads one or more `.pdb` coordinate files, remapping residue names back to chromatin annotation classes (or overriding with explicit sequence files); returns `(coords, chains, per_bead_types, distinct_types)`.
- `read_loop_anchors(files, chains)` — reads loop-anchor index pairs and shifts them onto absolute bead indices per chain.
- `write_xyz(filepath, data)` — writes a plain `.xyz` snapshot.
- `write_pdb(folder, name, step, chains, per_bead_types, data)` — writes one `.pdb` file per chain for a given step, mapping annotation labels back to placeholder residue names.
- `storeTrajectory` — a small class wrapping per-chain HDF5 (`.store`) files: `open()` creates/opens one handle per chain, `append(step, chains, data)` writes a new frame, and `close()` releases the handles. `__bool__` reports whether any handles are open.

Note: `write_pdb` contains a second code path (writing `.store`-style flat files with `SEQCHR`/`CHROM`/`LOOPS` records) that references `header`, `seqchr`, `body`, `loops`, `distinct_types`, `total_beads`, and `loop_anchors` — none of which are defined as parameters or locals in the function as currently written. That block will raise a `NameError` if reached; it looks like a leftover/incomplete migration from the legacy writer rather than working code.

### `engine.py`

`ChromatinEngine` is the orchestrator and by far the largest module. It is organized as:

- **Construction** — accepts an `EngineConfig` or loose keyword overrides; initializes bookkeeping state (`forces`, `metadata`, `_excluded_pairs`, a `storeTrajectory` instance) but does not touch OpenMM until `configure_platform` is called.
- **Platform/system setup** (`configure_platform`) — builds the `PlatformConfig`, computes `kT` from the configured reduced temperature, creates the OpenMM `System`, resolves the periodic box if requested, selects the backend platform (CUDA/OpenCL/CPU), and constructs the integrator (`_build_integrator` supports Langevin, VariableLangevin, Verlet, VariableVerlet, and Brownian).
- **Geometry seeding** (`seed_helix`, `seed_line`, `seed_random_walk`, `seed_from_file`) — thin wrappers that ingest a sequence file and delegate to `geometry.py`, auto-detecting `.pdb`/`.store` input when a coordinate file is supplied.
- **Coordinate/chain handling** (`set_chains`, `load_structure`, `set_positions`, `get_positions`, `get_velocities`, `perturb_positions`) — validates and stores bead positions as an OpenMM `Quantity`, guards against malformed shapes and NaNs, and re-pushes positions into a live context if one already exists.
- **Force registration** — one method per potential in `energy.py` (`add_flat_bottom`, `add_lj_shell`, `add_harmonic_backbone`, `add_bending`, `add_softcore`, `add_type_affinity`, `add_builtin_type_affinity`, `add_loops`, `add_custom_GSC`, `add_GSC_chromosome`), each storing the resulting force under a name in `self.forces` and updating `self.metadata` for provenance.
  - Note: `add_backbone` calls `energy.fene_backbone`, but `energy.py` (as uploaded) only defines `harmonic_backbone`, not `fene_backbone` — this method will raise `AttributeError` unless that function is added or the call is updated to `harmonic_backbone`.
- **Force removal** (`drop_force`, `drop_flat_bottom`) — locates a force by identity within the OpenMM `System` and removes it, reinitializing the context while preserving state.
- **Committing forces** (`_commit_forces`) — loads particle masses, deduplicates and applies bonded exclusions/exceptions across all registered forces, sets periodic vs. non-periodic nonbonded method, assigns force groups, and creates the OpenMM `Context`. Also writes a `platform_info.dat` describing the selected platform.
- **Time integration** (`advance`) — commits forces on first call, steps the integrator in sub-blocks, and includes a retry loop: if kinetic energy exceeds `blowup_threshold`, or NaNs appear, it resets positions and velocities and retries (up to 6 attempts) rather than crashing outright.
- **Observables** (`radius_of_gyration`, `_scaled_positions`) — Rg calculation, with position wrapping for periodic systems.
- **Reporting** (`report_state`, `report_forces`, `report_periodically`) — verbose console diagnostics on bond lengths, velocities, density, and per-force energy breakdowns (via `pandas`).
- **Snapshots/trajectory** (`open_trajectory`, `snapshot`) — writes frames to `.store` (default), `.xyz`, or `.pdb`.

### `optimizer.py`

`AdamRefiner` performs gradient-based (Adam or quasi-hyperbolic Adam) refinement of pairwise crosslink affinities against an experimental Hi-C map:

- `load_hic(path, ...)` — loads a dense Hi-C matrix (`.npy` or text), optionally Knight-Ruiz balances it, normalizes row-wise, symmetrizes, and masks out the diagonal band/thresholds; resets the running accumulator.
- `accumulate(coords)` — folds one simulation frame's pairwise contact probabilities (a tanh-based contact function of `mu`/`rc`) into a running sum.
- `updated_lambdas(lambda_file, frozen=None)` — computes the simulated-vs-experimental contact gradient, applies one Adam step (`_step`), optionally freezes specified index pairs at their old values, and returns the refined lambda table as a `DataFrame` along with a normalized `error` estimate.
- Optimizer state (moment/velocity/iteration) can be persisted to disk and resumed across process restarts when `AdamConfig.resume=True`.

### `maxent.py`

`MaxEntRefiner` is the alternative, non-gradient refinement strategy: it inverts the contact-probability covariance matrix directly (maximum-entropy / iterative-Boltzmann style), and does so separately for two parameter families:

- **Type-to-type affinities** — `accumulate_types(state)` bins pairwise contacts by chromatin annotation-class pair; `type_lambdas(exp_map)` solves for the lambda update via a pseudo-inverse of the covariance block and returns an updated lambda `DataFrame`.
- **GSC-chromosome (sequence-distance) profile** — `accumulate_ic(state)` bins contacts by genomic separation; `GSC_chromosome_lambdas(exp_map)` performs the analogous update for the tabulated distance profile.

Both update paths share `load_hic` (Knight-Ruiz balancing, normalization, masking — functionally identical to the copy in `optimizer.py`) and a `_pearson()` helper that reports the correlation between the accumulated simulated contact map and the experimental one, logged alongside a tolerance metric to disk (`tolerance_and_pearson_types` / `tolerance_and_pearson_IC`).

### `__init__.py`

Re-exports the public API — `ChromatinEngine`, `AdamRefiner`, `MaxEntRefiner`, `EngineConfig`, `PlatformConfig`, `InteractionParams`, `AdamConfig` — plus `TrajectoryStudio` from a `.analysis` subpackage that is imported eagerly here but not included in this code drop; heavier optional dependencies (e.g. scikit-learn) for that subpackage are only pulled in when `TrajectoryStudio` is actually used. Package version is `0.1.0`.

---

# Part 2 — Analysis subpackage

The analysis layer reads back the trajectories `engine.py` writes (`.store`/HDF5, or the legacy `.cndb`/`.ndb` formats) and computes structural, contact, radial, regional, free-energy/kinetic, and structural-variant observables from them. It is organized as a set of mixins, each holding a cohesive family of methods that all operate on the same `(T, N, 3)` coordinate-stack convention (`T` frames, `N` beads, 3 spatial dimensions) produced by `LoaderMixin.read_frames`.

### `_externals.py`

Lazy, fail-soft imports for two optional third-party backends: `Knot` (a knot-theory backend for topology analyses, e.g. Alexander polynomial) and `Chrom_utils` (converts legacy `.ndb` files to `.store`/HDF5). Both are attempted at import time and set to `None` on failure rather than raising, so the rest of the package still loads without them. The `require(obj, name)` helper raises a clear `RuntimeError` naming the missing backend at the point of use, instead of failing confusingly deep inside an analysis call.

### `loader.py`

`LoaderMixin` is the foundation every other analysis mixin builds on:

- `load_cndb(filename)` — opens a `.cndb` trajectory (auto-converting from `.ndb` via `Chrom_utils` if needed), and populates `ChromSeq`, `uniqueChromSeq`, `dictChromSeq` (label → bead indices), `Nbeads`, and `Nframes`.
- `read_frames(filename, frames=(1, None, 1), beadSelection=None, XYZ=(0, 1, 2))` — the main workhorse; opens the trajectory file and returns an `(n_frames, n_selected_beads, len(XYZ))` array over the requested frame range/bead subset/axis selection. Aliased as `xyz(...)` for backward compatibility.
- `read_bead_labels(seq_file, ...)` — loads a two-column bead-index/type-label file into a label array aligned to a bead selection, auto-detecting whether indices are 0- or 1-based.
- `__repr__` — a human-readable summary (frame count, bead count, distinct types) for interactive use.

### `shape.py`

`ShapeMixin` covers single-chain geometric descriptors and their time dependence:

- `gyration_radius(xyz)` — per-frame radius of gyration.
- `end_to_end(xyz)` / `end_to_end_across(xyz, idx_left, idx_right)` — end-to-end distance (first/last bead, or an arbitrary pair) with quartile summary stats.
- `ks_end_to_end(d_a, d_b)` — two-sample KS test between two end-to-end distance distributions.
- `mean_squared_displacement(xyz)` — per-bead MSD via an FFT-based (Wiener-Khinchin) autocorrelation, avoiding the O(T²) naive computation.
- `chirality(xyz, neig_beads=4)` — a local chirality parameter Ψ computed from four neighboring-bead vectors, per bead per frame.
- `structure_factor(xyz, q_range, n_q, n_directions)` — direction-averaged static structure factor S(q) for one frame, sampled over random q-vector orientations.
- `domain_orientation_angle(xyz, domainA_idx, domainB_idx)` — angle between the principal inertia axes of two bead domains, per frame, with mean/std summary.

### `contacts.py`

`ContactMixin` covers everything derived from pairwise distances, using the same soft-tanh contact kernel as the energy model (`P_ij = 0.5 * (1 + tanh(mu * (rc - r_ij)))`):

- `simulated_hic(xyz, mu, rc)` — trajectory-averaged full contact-probability matrix.
- `local_hic_between_sets(xyz, beads_A, beads_B, ...)` — contact map restricted to a rectangular block between two bead sets.
- `local_hic_per_compartment(xyz, compartments, ...)` — pairwise contact maps between every pair of named compartments (a dict of label → bead indices).
- `insulation_profile(xyz, beads, window, contact_cutoff)` — a contact-based insulation score (mean/std/SEM across frames) per bead, comparing upstream vs. downstream contact density.
- `cross_correlation_matrix(xyz, selection=None)` — normalized dynamical cross-correlation of bead displacements about their mean position.
- `contact_autocorrelation(xyz, pairs, r_contact, max_lag=None)` — average contact autocorrelation C(τ) over a set of bead pairs, plus the half-life τ where it first drops to half its initial value.
- `contact_dwell_and_wait(xyz, pairs, r_contact)` — per-pair contact lifetime (dwell) and inter-contact waiting-time distributions, built from binary contact run-lengths.
- `contact_survival_from_frames` / `contact_survival` / `contact_survival_by_compartment` — a family of contact-persistence "survival curve" computations (fraction of contacts still alive after ≥ L frames) for a set of anchor beads, either from a raw coordinate array, from a file (convenience wrapper), or split by A/B anchor compartment (the compartment-split variant also computes tail-amplitude ratios and survival at fixed thresholds).
- `voxel_occupancy(xyz, selection, box, nbins)` / `voxel_overlap(H_A, H_B, threshold)` — normalized 3D occupancy histograms for a bead selection, and a Jaccard-like overlap measure between two such histograms.

### `radial.py`

`RadialMixin` covers radial organization relative to the chromosome/nucleus center:

- `radial_profile_by_compartment(xyz, bead_types, R, compartments, ...)` — histograms ρ = r/R separately per compartment label, with several centering modes (`origin`, `manual`, `frame_mean`, `global_mean`), and can optionally write the histogram and summary tables to `.tsv`.
- `radial_position_dynamics(xyz, types, type_groups, radius, ref, ...)` — mean r/R over time, aggregated by bead type or custom groups, referenced to a centroid/origin/fixed point.
- `radial_distribution(xyz, beadSelection, radius, bins)` — the classic radial distribution probability g(r) about the per-frame centroid (implemented as an explicit, unvectorized shell-counting loop — expect this to be the slowest method in the module for large systems).
- `radial_distance_by_type(xyz, types, type_groups, center_mode, ...)` — per-group radial distance r(t) (mean/std/SEM) over frames, with several centroid definitions.

### `regions.py`

`RegionMixin` implements five region-of-interest (ROI) order-parameter families for MSM/PMF pipelines, each returning a per-frame series plus a state-fraction/dwell-time summary:

- `roi1_md_observables` — per-frame compartment order parameter (q_comp, phi_AB-style), a loop/bridge distance, radius of gyration, and a discretized MSM-style state label (A-like/B-like/C-like/Mixed) for a genomic window.
- `c_contact_fractions` — C-C / C-A / C-B contact counts and fractions for a "C island" (a block of C-type beads) against its surroundings.
- `mosaic_order_parameters` — compartment (q_comp) and mixing (q_mix) order parameters from pairwise A/B/C contact composition within an ROI.
- `tad_compaction` — end-to-end distance and Rg per frame, classified into compact/relaxed states (split at the trajectory median Rg) with dwell-time statistics.
- `boundary_insulation` — cross-boundary contact fraction across a specified boundary index, classified into insulated/partial/fused states via tertile thresholds, with dwell-time statistics per state.

### `landscape.py`

`LandscapeMixin` turns a trajectory into reaction coordinates, free-energy profiles, clusters, and discrete-time Markov-state models. Heavier optional dependencies (`scikit-learn`, `matplotlib`) are imported lazily inside the relevant methods:

- `q_free_energy(traj, delta_power, bins)` — a structural-similarity reaction coordinate Q relative to the first frame (Q-based folding-style order parameter) and its free-energy profile F(Q).
- `local_distance_features` / `pca_kmeans` / `embed_and_discretize` — feature engineering (z-scored pairwise distances in a window) and PCA + k-means clustering/discretization, used both for two-state labeling and for building MSM microstates.
- `pair_distance_series`, `order_labels_by_distance`, `label_fractions`, `two_state_kinetics` — turn a distance time series and cluster labels into a canonically-ordered (insulated=0/fused=1) two-state series, its state fractions, and dwell-time-derived rates/lifetimes.
- `pmf_profile_kbt` / `pmf_profile` — 1D potentials of mean force (PMFs) from a scalar time series, in kBT or physical units, with optional Gaussian smoothing.
- `count_transitions`, `transition_matrix`, `implied_timescales` — build a lag-time count matrix from discretized microstates, row-normalize it, and extract implied timescales from its eigenvalues (a minimal from-scratch MSM implementation).
- `analyze_heterogeneity` / `compare_heterogeneity` — end-to-end pipelines that chain clustering, kinetics, PMF, and MSM analysis for one trajectory, or diff two conditions (e.g. with/without a structural variant) against each other.
- `kmeans_scan` — elbow/silhouette diagnostics across a range of K for choosing cluster count.
- `compare_pmf_convergence` / `pmf_convergence_metrics` — segmented-PMF convergence diagnostics (optionally producing a `matplotlib` figure) that quantify how much of the trajectory is needed for a stable PMF and how flat the minimum is.
- `populations_from_score` / `msm_from_score` — threshold- or quantile-bin a 1D fusion/order score into two-state populations or a full discrete MSM.
  - Note: `populations_from_score(method="percentile")` ignores the `percentiles` argument entirely — it always sets the threshold to `0.5 * 1 = 0.5` regardless of what percentiles are requested. This looks like an incomplete implementation; use `method="otsu"` or `"fixed"` if you need a working threshold rule.

### `breakpoint_sv.py`

`SVMixin` provides structural-variant/breakpoint-centric observables, for studying a deletion or fusion junction and the kinetics of its "fusion" state:

- `breakpoint_features(xyz, idx_left, idx_right, ...)` — per-frame feature vector near a breakpoint: pair distance, cross-window contact fraction, local Rg, and mean inter-window distance.
- `embed_features` / `scan_k` / `label_breakpoint_clusters` — PCA (or UMAP, if installed) embedding of those features, a K sweep with inertia/silhouette diagnostics, and k-means clustering with clusters automatically named Insulated/Fused (or Mid-N for k > 2) by a combined distance+contact rank score.
- `sv_order_parameters(R, cutoff, pad, left_idx, right_idx, deleted_span)` — bridge distance across the deleted span, flanking-domain Rg, cross-contact fraction, local insulation, and a P(s)-decay slope, all per frame. `_resolve_flanks` adjusts bead indices depending on whether the deletion has already been excised from the bead array (`nbeads == 1000`) or not.
- `label_survival`, `indicator_autocorr`, `hazard_from_survival` — no-exit survival curves, FFT-based autocorrelation, and discrete hazard rates for a binary state-label series (e.g. insulated vs. fused).
- `bead_distance_series`, `cross_boundary_contact`, `voxel_overlap_series`, `lr_velocity_correlation` — the four raw component signals (distance, tanh-kernel contact, voxel-occupancy Jaccard overlap, and velocity correlation) used to build the composite fusion index.
- `fusion_index(xyz, idx_left, idx_right, ...)` — combines the four signals above (after robust min/max rescaling) into a single weighted composite score S(t) describing how "fused" the breakpoint region is at each frame.
- `classify_fusion_frames` — a simpler, self-contained version of the same idea (distance/contact/jump/velocity, median-split) that labels frames as insulated or fused without going through `fusion_index`.

---

## Known issues found while documenting

Cross-checking the engine and analysis modules against each other and against how their own methods call one another surfaced these gaps:

1. `ChromatinEngine.add_backbone` (engine.py) calls `energy.fene_backbone(...)`, which does not exist in `energy.py` (only `harmonic_backbone` is defined). Calling `add_backbone` will fail with `AttributeError`.
2. `io_formats.write_pdb` has an unreachable-looking second block (the `.store` flat-file writer) that references undefined names (`header`, `seqchr`, `body`, `loops`, `distinct_types`, `total_beads`, `loop_anchors`). It will raise `NameError` if executed.
3. `ChromatinEngine.advance` falls back to `self.steps_per_block` when called with `steps=None`, but `steps_per_block` is never assigned anywhere in the class. Always pass an explicit `steps` value to `advance`.
4. `chromodyn/__init__.py` imports `TrajectoryStudio` from a `.analysis` subpackage, but none of the eight analysis files in this drop define a `TrajectoryStudio` class or an `analysis/__init__.py` — only the seven independent mixins (`LoaderMixin`, `ShapeMixin`, `ContactMixin`, `RadialMixin`, `RegionMixin`, `LandscapeMixin`, `SVMixin`). Something (presumably `analysis/__init__.py`, not included here) is expected to combine them into one `TrajectoryStudio(LoaderMixin, ShapeMixin, ...)` class.
5. Several analysis methods reference attributes that are never defined anywhere in these eight files: `contacts.py`'s `contact_survival_by_compartment` calls `self.load_store(...)` and reads `self.Type_conversion`; `radial.py`'s `radial_position_dynamics` reads `self.Type_conversion`/`self.Type_conversionInv`. These must be supplied by whatever class assembles the mixins (see #4) — they won't work if the mixins are used standalone.
6. `landscape.py`'s `populations_from_score(method="percentile")` ignores its `percentiles` argument and always thresholds at a hardcoded 0.5. Use `"otsu"` or `"fixed"` for a threshold that actually reflects its parameters.

None of these block using the bulk of the toolkit — most force builders, seeding/I/O paths, and analysis mixins check out cleanly — but all six are worth fixing (or working around) before relying on the specific methods named above.

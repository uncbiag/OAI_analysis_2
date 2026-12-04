# Changelog

Each release has two parts: **What might look different**, in plain language for people who use the results, and
**Engineering changes**, for people who run or develop the code. Numbers come from the regression benchmark: 12 OAI
knee images and the bundled test case, compared with `tools/compare_outputs.py` against a reference run of the
previous version (`f198a2f`).

## Unreleased: Phase 1 refactor

### What might look different

- **Femoral cartilage is slightly thicker.** Thickness is now measured on the cartilage surface as found in the
  image. Before, it was measured on a smoothed copy, about 0.3 mm away from the real surface on average. On the
  benchmark cases:
  - femoral cartilage: +0.03 to +0.16 mm in the average over the map (about +6%), in every case;
  - tibial cartilage: −0.09 to +0.10 mm, with no consistent direction;
  - per point, maps differ by 0.12–0.32 mm on average, and by up to 3.8 mm at single points.

  Values may also be a little noisier, as they are no longer smoothed. Do not mix results from before and after
  this change in one analysis. The old method is still available (`thickness_estimator: {back_mapping:
  transform}`), and with it, results match the previous version within the run-to-run noise.
- **The intensity bias is corrected (N4) before segmentation.** The 8-channel knee coil of the 96-month visit
  leaves a strong intensity bias, under which the segmentation lost up to two thirds of the cartilage. On all 47,857
  OAI knee images, with N4:
  - 96M visits scanned with that coil: Needs Review falls from 33.5% to 17.0%, and the spread of the thickness
    change from baseline (SD) from 0.125 mm (femoral) and 0.140 mm (tibial) to 0.107 mm, as at 72M;
  - the other visits: thickness maps change by less than 0.01 mm on average (correlation 0.98–0.99), about the
    run-to-run noise;
  - at 96M, femoral thinning from baseline now looks smaller (−0.04 mm) than at 72M (−0.06 mm). N4 may
    overcorrect these scans a little: check 96M femoral changes before relying on them.

  `preprocessor: {n4_shrink_factor: null}` turns it off.
- **Nothing else changes in the results.** Without N4, the image preparation, the cartilage segmentation and the
  surfaces in the image are identical to the previous version. Registration to the atlas varies a little from run to
  run, as before: maps of the same case differ by 0.035 mm on average between two runs.
- **Cases can be marked *Needs Review*.** Automatic checks now flag results that look unusual, with a note in plain
  English, e.g. "37.6% of the femoral cartilage is outside its largest piece". On the benchmark cases they flag all
  the cases a Dec 2024 manual review found problems in, and none of the clean ones. See the
  [reviewer guide](docs/reviewer_guide.md). A run of 148 knees (11 patients, all visits) set the review
  threshold for cartilage outside its main pieces to 10%: at 5%, some knees were flagged at every visit for
  their normal anatomy. A project also compares each visit with the same knee's other visits: a finding the knee
  has at most visits, such as lost cartilage, no longer flags it, and a visit unlike the others is flagged. See
  [comparing the visits of a knee](docs/projects.md#comparing-the-visits-of-a-knee). The thresholds were then set
  on a run over all 47,857 OAI knee images. On 457 of its cases graded visually from their pictures (by AI agents;
  a sample weighted towards cases near the thresholds), 85% of the problems are flagged with 4.5% false alarms.
  `needs_review.csv` lists the flagged cases, worst first. A real problem ranks above a good case 89% of the time.
  With N4, 45,782 cases succeed, 2,064 (4.3%) need review, and 11 fail: 6 crashed in the thickness step (fixed
  since), 3 have no cartilage found, and 2 are DICOM series whose slices cannot be put in order.
- **Each case has pictures to look at**: the cartilage found on an MRI slice, and the thickness maps on a fixed
  0–5 mm colour scale.
- **Results come much faster**: about 1 minute per case instead of 4.5 on the same GPU (RTX 5060 Ti), mainly because
  the networks are loaded once for many cases and GPU memory is freed between them. Cases run in parallel: about
  30 s per case on that workstation, and all 47,857 OAI knee images in 4.2 days on a machine with 4 GPUs.
- **Fewer crashes.** A failing case no longer stops the others. One case that used to stop the whole batch
  (9135902, left knee, 0M) succeeded in both full runs. A knee scanned more than once at a visit
  uses one of the series instead of failing. Tibial cartilage in one piece, or femoral cartilage missing in the
  middle, no longer crashes the thickness step: such cases (almost no cartilage, or a partial scan) need review.

### Engineering changes

- **Package.** Installable with `pip` from any directory; Python 3.11 or newer; Apache-2.0 license in
  `pyproject.toml` too; dependency ranges instead of exact pins; version from git tags. Network weights and test
  data download, with checksums, into a per-user cache (`OAI_ANALYSIS_DATA` overrides it) instead of the working
  directory. The atlas is part of the package. ITK (`itk`, `itk-cuberille`, `itk-parabolicmorphology`) is in
  the optional `itk` extra, `pip install "oai-analysis[itk]"`, so that a local build of ITK 6 can be used instead.
  Works with ITK 5.4.8 or newer, and ITK 6. Releases go to PyPI when a version tag is pushed
  (`.github/workflows/publish.yml`, through PyPI's Trusted Publishing).
- **Stages.** The pipeline is seven steps, each done by a replaceable stage class with its parameters as fields
  (`oai_analysis/stages/`). `OAPipeline` runs them in a fixed order and loads the networks once. See
  [the pipeline](docs/pipeline.md) and the [Python API](docs/api.md).
- **Config.** Stages and parameters can be chosen in a YAML file (`--config`, `project.yaml`);
  `oai-analysis config dump` prints the defaults. Other packages can add stages through the `oai_analysis.plugins`
  entry point. See the [config reference](docs/config.md) and [writing a plugin](docs/plugins.md).
- **Second implementations**, chosen by config: `gradicon_knee` registration, `precomputed` segmentation (probability
  maps from files), `marching_cubes` surfaces, `distance_transform` thickness.
- **Projects** (`oai-analysis init | run | status`): a folder per project with every step's outputs and a
  `provenance.json` (parameters, software versions, git commit, GPU, input and output hashes). `run` resumes,
  retries failures, and after a config change redoes only what it affects. Statuses Succeeded, Needs Review, Failed,
  Outdated, Incomplete, Running, Not started; `index.parquet`; plain-English run summaries; a failing case does
  not stop the others. See [projects](docs/projects.md). A knee scanned more than once at a
  visit gets the series with the most voxels, then the one acquired last, with a warning, instead of an error.
- **Parallel runs.** A project runs its cases in parallel: one process per GPU segments and registers them, and
  CPU worker processes (`workers`, default `auto`) preprocess and finish them. It uses the GPUs and CPUs it is given,
  e.g. by a SLURM job. On a workstation with one 16 GB GPU and 24 CPU threads, a case takes 31 s instead of 70 s.
  `run --workers N` sets the number of CPU worker processes. The U-Net segments one patch at a time
  (its `batch_size` parameter, 4, is gone): as fast, with a third of the GPU memory. See
  [parallel runs](docs/projects.md#parallel-runs).
- **Storage.** A project case takes about 330 MB with every step's outputs (340 MB with every intermediate output)
  instead of 1050 MB: compressed NRRD images and HDF5 transforms instead of uncompressed NRRD and 300 MB text
  transforms. `retention` sets what each step keeps; by default, the input image, the atlas-mapped surfaces and the
  biomarkers: about 30 MB per case. The single-image command writes the same files as before.
- **Sanity checks** on every default stage, with thresholds as stage parameters; thumbnails per case. The built-in
  stages record their measures in `provenance.json`, so a changed threshold rechecks the recorded measures instead
  of redoing the steps (`tools/record_measures.py` adds the measures to older projects). `needs_review.csv` ranks the
  flagged cases by how far past its limit their worst finding is.
- **Preprocessing** corrects the intensity bias with N4 (`n4_shrink_factor`, default 4: the bias field is fitted to
  the image shrunk 4 times along each axis), before windowing.
- **Kept working:** `oai-analysis IMAGE OUT left|right` and `pipeline_cli.py` (what knee-sarg runs), and
  `analysis_pipeline()`, with the same output file names.
- **Moved:** `mesh_processing`, `thickness_computation` and `cartilage_shape_processing` are now in
  `oai_analysis.algorithms`; the segmentation network code is in `oai_analysis.stages.segmentation`.
- **Removed:** `AVSM_Registration`, `dask_processing.py` and its notebooks. `AnalysisObject` is deprecated, kept
  for the notebooks.
- **Tests and CI.** Unit tests per stage, a CPU smoke test of the whole pipeline, restored asserts, a CPU workflow
  with cached downloads, and a GPU workflow with an optional regression job (`tools/run_baseline.py`).
- **Documentation** in `docs/`.
- **Reproducibility.** `seed` (default 0) seeds the random number generators at every step; `deterministic: true`
  uses torch's deterministic algorithms, which cuts the run-to-run differences of registration about 70-fold and
  makes it about 5 times slower. Both are recorded in provenance.
- **Docker.** A `Dockerfile` for an image with CUDA PyTorch and the network weights, which runs offline. Provenance
  records the image, the git commit it was built from, and its digest when given (`OAI_ANALYSIS_IMAGE_DIGEST`). The
  `docker` workflow builds it and runs the smoke test in it.

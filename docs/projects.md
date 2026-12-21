# Projects

A project is a folder with the cases to process, the settings, and every result with a record of how it was made.
Everything `oai-analysis` needs to know about a project is in that folder, so it can be copied, resumed on another
machine, or read by other programs.

## The project folder

```
M:/OAI_projects/pilot/
  project.yaml          settings: the pipeline config, data root, workers, retention, storage formats
  cases.csv             one row per case: case_id, patient_id, month, laterality, input
  index.parquet         one row per case: status, the step that failed, a note, the review flags, ...
  needs_review.csv      the cases that need review, the worst first
  knees.parquet         written by `oai-analysis table`: a row per knee and visit, for statistics
  knees_columns.csv     what each column of knees.parquet holds
  runs.jsonl            one line per `oai-analysis run`: when, the command, how many cases, the software versions
  logs/
    2026-10-29T130729.log           everything, including what the stages print
    2026-10-29T130729.summary.txt   one plain-English line per finished case
  cases/
    9016304/
      96M_LEFT/         one case: patient 9016304, 96-month visit, left knee
```

- `project.yaml` takes the settings of the [config reference](config.md). `oai-analysis init --config FILE` starts
  from a config file; otherwise it holds the full default pipeline config.
- `cases.csv` can be edited, e.g. to add cases. `input` is a file or a DICOM folder, relative to `data_root` (or
  absolute). Case IDs from a manifest look like `9016304_96M_LEFT`; any unique ID works.
- **A visit with several scans of the same knee** (208 knee visits in the full OAI manifest, mostly repeat scans
  from the same session) gets one: the series with the most voxels, then the one acquired last, since a scan is
  usually repeated because the first one had a problem. A warning names the series used and those skipped. The
  same happens if a case ID appears twice in an edited `cases.csv`.
- `index.parquet` is rewritten after every case. Read it with `pandas.read_parquet` or DuckDB.
- `needs_review.csv` is rewritten with it: the Needs Review cases, ordered by how far past its limit their worst
  flag is (`times_over_limit`; see [Sanity checks](#sanity-checks)), with that flag in `note` and all of them in
  `review`. Start a review at the top.

### A case's folder

```
cases/9016304/96M_LEFT/
  case.json                  the input path, its sha256, the patient, visit and knee
  thumbnails/
    segment_overlay.png      the sagittal slice with the most cartilage, FC in red, TC in blue
    atlas_map_FC.png         the 2D thickness maps, on a fixed 0–5 mm scale so cases compare
    atlas_map_TC.png
  01_preprocess/   image.nrrd                                     provenance.json
  02_segment/      FC_prob.nrrd  TC_prob.nrrd                     provenance.json
  03_register/     phi_AB.h5  phi_BA.h5                           provenance.json
  04_mesh/         FC_mesh.vtk  TC_mesh.vtk                       provenance.json
  05_thickness/    FC_thickness.vtk  TC_thickness.vtk             provenance.json
  06_atlas_map/    FC_atlas.vtk  TC_atlas.vtk                     provenance.json
  07_biomarkers/
    thickness_map_2d/   FC_thickness.npy  FC_thickness.png  TC_...   provenance.json
```

[The pipeline page](pipeline.md) says what each step does. The results most people want are the 2D maps in
`07_biomarkers/thickness_map_2d/` and the atlas surfaces with thickness in `06_atlas_map/` (VTK files; the
`vertex_thickness` array has the thickness in mm).

## Statuses

`oai-analysis status PROJECT` shows each case's status, a mark per step, and a note.

| Status | Meaning |
|---|---|
| **Succeeded** | Every step is done and no sanity check flagged anything. |
| **Needs Review** | Every step is done, but a sanity check flagged something; the note says what. See the [reviewer guide](reviewer_guide.md). |
| **Failed** | A step failed; the note says which and why. The steps before it are kept. |
| **Outdated** | A setting changed since the case ran; the note says which (e.g. `registerer.finetune_steps changed 2 -> 5`). |
| **Incomplete** | Some steps are done, and the run stopped before the rest (e.g. it was interrupted). |
| **Running** | A run is working on it now. |
| **Not started** | Nothing done yet. |

Step marks: `✓` done, `!` done but flagged for review, `✗` failed, `~` outdated, blank not done.

Selectors, for both `status` and `run`:

| Option | Cases |
|---|---|
| `--cases ID,ID` | these |
| `--failed` | Failed |
| `--failed-at STEP` | failed at this step: `preprocess`, `segment`, `register`, `mesh`, `thickness`, `atlas_map`, `biomarkers/thickness_map_2d` |
| `--stale` | Outdated |
| `--needs-review` | Needs Review |

`status --csv FILE` also writes the table to a CSV file, with all the review messages.

## Running, resuming and redoing

`oai-analysis run PROJECT` does every step that is not done and up to date, for the selected cases (all by default).
So the same command:
- **resumes** an interrupted run: finished steps are kept, and an Incomplete case continues where it stopped;
- **retries** Failed cases from the step that failed;
- **redoes outdated work**: after a setting changes, only the steps it affects and the steps after them.

It leaves Succeeded and Needs Review cases alone. `--from STEP` redoes a step and everything after it even if it is
up to date, e.g. after replacing the files a `precomputed` segmenter reads.

**Failures.** A step that raises an error fails its case, and the run goes on with the others. Its
`provenance.json` records the error and the traceback. A crash of one of its processes (e.g. a segmentation fault in
compiled code) stops the run; the cases it was working on show as Incomplete, and the next `run` resumes them.

**The device.** With `device: auto` (the default) a project runs on the GPU, and stops with a message if there is
none, rather than run on the CPU without being asked. Set `device: cpu` in `project.yaml` to run on the CPU.

**Watching a run.** A case's `running.json` gets a heartbeat every minute, and steps that take more than 5 minutes
log that they are still working, so a stalled run shows in the log. `status` from another window shows which cases
are Running.

### Parallel runs

Cases run in parallel, on the CPUs and GPUs the `run` process may use:

- One process per GPU loads the networks once, and segments and registers the cases, one at a time, taking them
  from a queue that all GPUs share. It saves the outputs, and leaves their checks and thumbnails to the CPU worker
  that finishes the case.
- `workers` CPU worker processes (default `auto`: one per two CPUs, less one per GPU) do the rest: preprocessing,
  and once a case's GPU steps are done, the mesh, thickness, atlas map and biomarkers. A free worker finishes the
  earliest case that is ready, unless few cases wait for the GPUs; then it preprocesses the next one. So the cases
  started first finish first, and idle CPUs preprocess ahead.

Each process gets an equal share of the CPUs for its threads, so they do not compete for them. A case's steps pass
it on through its folder, so each process holds only the case it works on: about 1–2 GB of memory per process.
`run --workers N` sets the number of CPU worker processes, and `--workers 0` runs everything in the `run` process,
one case after another (e.g. to debug a stage). A pipeline passed to `Project.run()` is sent to the worker
processes, so its stages must be importable there (defined in a module, not a notebook).

On a workstation with one 16 GB GPU (RTX 5060 Ti) and 24 CPU threads, 27 cases took 31 s each, against 70 s with
the cases one after another. The GPU process is the bottleneck there: of its 28 s per case, 20 s are the networks
and most of the rest is writing the compressed probability maps and transforms. Where the CPUs are the bottleneck instead (many GPUs per CPU),
the run is as fast as the CPU workers.

**On a SLURM cluster**, one job with a few GPUs and CPUs runs a whole project. The run uses the GPUs SLURM gives the
job (`CUDA_VISIBLE_DEVICES`) and the CPUs (the job's CPU affinity), so nothing needs configuring:

```bash
#!/bin/bash
#SBATCH --job-name=oai-pilot
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
source ~/oai-env/bin/activate
oai-analysis run /shared/OAI_projects/pilot
```

A job that ends (e.g. at its time limit) leaves its unfinished cases to the next `run`, which resumes them; a run on
another node takes over the cases the ended job was working on once their heartbeat is 5 minutes old. A GPU needs
about 16 GB for the two networks.

## A table for statistics

`oai-analysis table PROJECT` writes `knees.parquet`, with a row per case, that is per knee and visit:
- the case: `case_id`, `patient_id`, `month`, `visit` (the OAI's code: V00 baseline, V01 12 months, V03 24
  months, ...), `side`, `exam_date`;
- its `status`, and what a Needs Review case's checks flagged (`review`);
- 33 columns of the OAI's non-imaging data about the knee and visit: sex, age, BMI, cohort, the KL grade, joint
  space narrowing and width, alignment, WOMAC and KOOS pain and function, knee pain severity, pain medication,
  depression, physical activity, education, smoking, comorbidity, the FNIH study's group, and knee replacement
  (`tkr_type`; `tkr_years`: years from this MRI to it);
- the thickness of each cartilage plate and subregion (see [the pipeline](pipeline.md#7-biomarkers-2d-thickness-maps)):
  its mean, the mean of its thinnest and thickest 1%, and its denuded percentage, e.g. `thickness_cMT_mean`, for 25
  regions, and the mean thickness of the medial and lateral femorotibial compartments (`thickness_MFTC_mean`). They
  are measured in the latest 2D maps, also when outdated: `status` says whether a case is up to date.

`knees_columns.csv` says what each column holds and where it comes from. The non-imaging data come from the OAI
tables of the NIMH Data Archive, in `DATA_ROOT/OAINonImaging` (or `--source DIR`); without them, the table has the
rest. They lack some of what the OAI collected: BMI at baseline, KL grades after 12 months, WOMAC at 36 and 72
months. The table takes 11 to 14 minutes for the 47,857 cases of the full OAI.

With pandas, selecting, following a knee over time, and adding any other column of the NDA tables:

```python
import pandas as pd
from oai_analysis.table import read_nda

knees = pd.read_parquet("M:/OAI_projects/pilot/knees.parquet")
women_in_70s = knees.query("sex == 'F' and 70 <= age < 80 and status == 'Succeeded'")
first_visit = knees.sort_values("month").groupby(["patient_id", "side"]).thickness_cMT_mean.transform("first")
knees["cMT_loss"] = first_visit - knees.thickness_cMT_mean   # mm lost since the knee's first visit
moaks = read_nda("O:/OAI/OAINonImaging/mrisemiquant01.txt")  # one row per patient, visit and side
knees = knees.merge(moaks[["patient_id", "visit", "side", "mbmstmc"]], on=["patient_id", "visit", "side"],
                    how="left")
```

`table.read_maps(project, case_ids)` stacks the cases' 2D thickness maps into an array per cartilage, in the cases'
order, to go with a selection of the table's rows. [StatisticsDemo.ipynb](../notebooks/StatisticsDemo.ipynb) shows
all of this on the full OAI.

## When is a step up to date?

Each step's `provenance.json` holds a *fingerprint*: a hash of the stage's name, version and parameters, its network
weights, the atlas, and the hashes of the files it read. A step is done if its fingerprint still matches. So it is
redone when:
- its stage or any parameter that affects its results changes in `project.yaml`;
- a step it reads was redone and gave different results (the input changed too: `preprocess` hashes the input
  image).

Two kinds of parameters do not count, and the [config reference](config.md) marks them:
- *speed* parameters (a plugin stage's `performance_params`) change only how fast a stage runs;
- *check* parameters are sanity-check thresholds. Changing one makes the step Outdated, and `run` rechecks the step
  without redoing it: from the measures in its `provenance.json`, or, for a stage that records none, from its saved
  outputs (a few seconds per case). Changing `max_thickness_mm` needs the thickness outputs, as the measures count
  the vertices above the old value.

## Provenance

`provenance.json` in each step folder records how its outputs were made:

| Field | Content |
|---|---|
| `step`, `implementation`, `implementation_version` | e.g. `segment`, `unet3d_oai`, `1` |
| `status` | `complete` or `failed`, with `error` and `traceback` when failed |
| `params`, `check_params` | the stage's parameters and sanity-check thresholds |
| `weights` | the sha256 of the network weights used |
| `inputs`, `outputs` | the files read and written, with their sha256 |
| `fingerprint` | see above |
| `software` | versions of oai-analysis, Python, torch, ITK, VTK, ..., the git commit, and whether it had uncommitted changes |
| `environment` | host, platform, device, GPU, CUDA version, the command, `seed`, `deterministic`, and the `container` image and digest when run in one |
| `run_id`, `started`, `finished`, `duration_s` | when, and how long; `run_id` names the run's log in `logs/` |
| `qc` | the sanity-check findings: severity (`info`, `review`, `fail`), code, plain-English message, measured value |
| `measures` | the numbers the checks looked at, from which new thresholds recheck the step |

The hashes are kept even when `retention` deletes the files, so the record of what was computed survives.

## Sanity checks

After each step, its stage checks the outputs. A *fail* finding fails the case. A *review* finding lets the case
finish and marks it Needs Review. An *info* finding only records a measured value. All findings are in the step's
`provenance.json`.

| Step | Check | Default threshold |
|---|---|---|
| Preprocess | axes point the same way as the atlas' | fail otherwise |
| | spacing and size are the OAI DESS ones | review if spacing is 50% off, or size differs |
| | median intensity after windowing | info |
| Segment | each structure is found | fail otherwise |
| | volume | review outside 4.5–24 ml (FC), 1.8–10 ml (TC) |
| | share of the volume outside the largest piece (FC) or two pieces (TC) | review above 10% |
| | the network's mean uncertainty over the cartilage | review above 0.3 |
| Register | share of the transform that folds space | review above 1% |
| | correlation of the warped image with the atlas | review below 0.70 |
| Mesh | the surface is not empty | fail otherwise |
| Thickness | share of the surface thicker than 6 mm | review above 1% |
| Atlas map | share of the atlas surface without thickness | review above 20% |

The thresholds were tuned on the regression benchmark cases and the cases a Dec 2024 manual review found to have
problems: those problem cases are all flagged, and the clean ones are not. The spacing, volume, similarity and
no-thickness ones were then adjusted on a visual review of 457 cases of the full OAI run (47857 cases), picked on
both sides of each threshold, to flag fewer cases. They are stage parameters, so each project can change them in
`project.yaml`.

**How far past its limit a flag is** ranks the cases in `needs_review.csv`: the ratio of the value to the
threshold it crossed, whichever way, e.g. 2 for twice the largest share without thickness, or for half the
smallest volume. For a departure from the knee's other visits (below), it is the departure over its limit. Among the
flagged cases of the visual review, a case graded a problem ranks above a case graded fine 89% of the time; counting
the flags instead, 87%. A flag without a threshold (e.g. a spacing, or a plugin's flag) ranks last.

### Comparing the visits of a knee

A fixed threshold cannot tell a processing problem from the knee itself: a knee that has lost cartilage has little
of it at every visit. So a project also compares each finished case with the other finished visits of the same knee
(the same `patient_id` and `laterality` in `cases.csv`), when there are at least two:

- **A visit that departs from the knee's other visits is flagged**, even within the fixed thresholds, e.g. a
  femoral cartilage volume of 6.5 ml in a knee with 12.7 ml at its other visits. Either the processing went wrong
  or the knee changed; the note says which value and by how much. Only the worse direction counts: a volume above
  the knee's median was not a problem in the full OAI run.
- **A flag the knee usually has can be dropped**, for the checks listed in `knee_typical`: e.g. a tibia with no
  thickness on 30% of the atlas surface at most visits may have lost cartilage. The case is then not marked Needs
  Review for it, and the note goes to the `knee_typical` column of `index.parquet` instead. None are listed by
  default: in the full OAI run, 40 of the 48 visually confirmed failures that ended up Succeeded had a flag dropped
  this way, nearly all a large area without thickness repeated at every visit of the knee.

By default, a visit is flagged with a volume 35% below the median of the knee's other visits, 5 points more of it
outside its main pieces, an uncertainty 0.11 higher, or 10 points more of the atlas surface without thickness. The
similarity to the atlas is not compared: in the visual review of the full OAI run, most visits flagged for it were
fine or had a minor problem.

On 148 knee visits (11 patients), the comparison flagged 3 cases more. Two of those 3 disagree most with an
earlier run of the 2019 pipeline, and no fixed threshold caught them. Finishing a visit can change how the knee's
other visits compare, so their status can change too. The limits are the `longitudinal` setting (see the [config reference](config.md)).

## Reproducibility

Everything before registration (preprocessing, segmentation) gives exactly the same results every time on the same
machine. Registration does not: uniGradICON is fine-tuned on each case, and some GPU operations it uses add up
numbers in a varying order. Two runs of the same case differ by 0.035 mm on average in the 2D maps (0.12 mm at the
95th percentile, up to 2.6 mm at single points).

- `seed` (default 0) seeds Python's, numpy's and torch's random number generators at the start of every step, so a
  case draws the same random numbers whether it runs in one go, is resumed, or runs alongside others.
- `deterministic: true` makes torch use deterministic algorithms where it has them. On the bundled case, two runs then
  differed by 0.0005 mm on average (0.002 mm at the 95th percentile, up to 1.1 mm at single points), about 70 times
  less. Two of the operations registration needs (`grid_sampler_3d_backward`, `avg_pool3d_backward`) have no
  deterministic version on the GPU, which is the difference that remains. Registration took about 5 times as long
  (163–183 s against 36 s); the other steps took the same time.
- Results still differ slightly between GPUs, drivers and library versions, and between a GPU and the CPU.

Both settings, and the container image when run in one (see [Docker](install.md#docker)), are recorded in every
`provenance.json`.

## Retention and storage

`retention` in `project.yaml` sets what each step keeps once its case finishes:

| Value | Kept |
|---|---|
| `keep` | the step's outputs: enough to resume or redo from the step after it |
| `keep_all` | also the stage's intermediate outputs (e.g. `FC_inner.vtk`, the surfaces moved into atlas space) |
| `delete` | only `provenance.json` |

The defaults keep the input image, the atlas-mapped surfaces and the biomarkers, along with the thumbnails and
every `provenance.json`: about 30 MB per OAI case, 25 MB of it the input. Keeping every step's outputs takes about
330 MB.

```yaml
retention:
  input: keep          # the input image as read, in compressed NRRD: 00_input/input.nrrd
  preprocess: delete
  segment: delete
  register: delete
  mesh: delete
  thickness: delete
  atlas_map: keep
  biomarkers: keep     # all the biomarker extractors
```

`input` takes `keep` or `delete`; the input is saved when preprocessing runs, in the pixel type of the file. A
failed case keeps every output, to look at. A step that needs deleted files gets them by redoing the earlier steps. New check thresholds do not
need them: the checks are judged again from the measures in `provenance.json`. A project processed before the
measures were recorded gets them, from its recorded findings, with `python tools/record_measures.py PROJECT`.

`storage.image_format` (`nrrd` or `nii.gz`) and `storage.transform_format` (`h5` or `tfm`) set the file formats.
The defaults, compressed NRRD and HDF5, keep the values exactly and are small: the old single-folder layout took about 1 GB per
case, mostly in 300 MB text transforms.

## From Python

```python
from oai_analysis.project import Project

project = Project("M:/OAI_projects/pilot")
for s in project.status():
    print(s.case_id, s.status, s.note)
project.run(case_ids=["9016304_96M_LEFT"], from_step="mesh")
```

See the [Python API](api.md).

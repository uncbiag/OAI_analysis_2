"""
A project: a folder with the cases to process, the pipeline config, and every case's outputs and provenance.

    PROJECT/
      project.yaml     pipeline config, data root, workers, retention and storage formats
      cases.csv        one row per case: case_id, patient_id, month, laterality, input
      runs.jsonl       one line per `oai-analysis run`
      index.parquet    one row per case: status, the step that failed, a note, the review flags
      needs_review.csv the cases that need review, the worst first (see write_index)
      logs/            the full log and a plain-English summary of each run
      cases/9016304/96M_LEFT/
        case.json                 the input and its hash
        thumbnails/               small pictures to look at: the segmentation, the 2D thickness maps
        00_input/                 input.nrrd: the input image as read (see DEFAULT_RETENTION)
        01_preprocess/            image.nrrd, provenance.json
        ...
        07_biomarkers/thickness_map_2d/

A step is done when its provenance.json says so and its fingerprint (see provenance.py) still matches the config
and the outputs of the steps it reads. `run` redoes everything else, so it resumes an interrupted run and redoes
only the steps a config change affects. Cases run in parallel (see parallel.py): CPU worker processes preprocess
and finish them, and one process per GPU segments and registers them. A step that raises fails its case only.

After a step works, its stage's check() looks at the outputs (see Stage.check). A "fail" finding fails the case,
and a "review" one marks it Needs Review. The findings are kept in provenance.json. Changing a check's
thresholds (its stage's check_params) rechecks the outputs without redoing the step.
"""
import contextlib
import csv
import dataclasses
import datetime
import json
import os
import shutil
import sys
import threading
import time
import traceback
import warnings
from dataclasses import dataclass
from pathlib import Path

from oai_analysis import config, io, longitudinal, provenance, qc

CASE_COLUMNS = ("case_id", "patient_id", "month", "laterality", "input")
# what each step keeps once its case finishes: keep_all its outputs and intermediates (e.g. FC_inner.vtk), keep its
# outputs, delete them (a later step that needs them gets them by running the step again). The provenance is always
# kept. input: keep saves the input image, as read, in compressed NRRD
RETENTION = ("keep_all", "keep", "delete")
DEFAULT_RETENTION = {"input": "keep", "preprocess": "delete", "segment": "delete", "register": "delete",
                     "mesh": "delete", "thickness": "delete", "atlas_map": "keep", "biomarkers": "keep"}
IMAGE_FORMATS = ("nrrd", "nii.gz")
TRANSFORM_FORMATS = ("h5", "tfm")
DEFAULT_SETTINGS = {"data_root": None, "retention": DEFAULT_RETENTION, "workers": "auto",
                    "storage": {"image_format": "nrrd", "transform_format": "h5"}, "longitudinal": None}

# case statuses, in plain language
SUCCEEDED, NEEDS_REVIEW, FAILED, OUTDATED, INCOMPLETE, NOT_STARTED, RUNNING = (
    "Succeeded", "Needs Review", "Failed", "Outdated", "Incomplete", "Not started", "Running")
FINISHED = (SUCCEEDED, NEEDS_REVIEW)  # statuses `run` leaves alone
# step states
DONE, STEP_FAILED, STEP_OUTDATED, MISSING = "done", "failed", "outdated", "missing"

HEARTBEAT_SECONDS = 60  # how often a running case updates its running.json
RUNNING_TIMEOUT_SECONDS = 5 * 60  # a running.json older than this was left by a run that stopped
# bump when the findings that checks record change form, so that `run` checks every step again (2: their limits)
CHECKS_FORMAT = 2
PROGRESS_EVERY_SECONDS = 5 * 60  # how often a long step logs that it is still working


class DeviceError(RuntimeError):
    pass


@dataclass
class CaseStatus:
    case_id: str
    status: str
    steps: dict[str, str]  # step name -> state
    note: str = ""
    failed_step: str | None = None
    duration_s: float = 0.0  # of the steps that are done
    last_run_s: float = 0.0  # of the steps that are done, run by the latest run that worked on the case
    finished: str | None = None  # when the last step finished
    review: dict[str, list[str]] = dataclasses.field(default_factory=dict)  # step -> messages of its review flags
    times_over_limit: float | None = None  # how far past its limit the worst review flag is (see qc.times_over_limit)
    knee_typical: list[str] = dataclasses.field(default_factory=list)  # flags dropped as usual for the knee
    qc: dict[str, list[dict]] = dataclasses.field(default_factory=dict, repr=False)  # step -> findings, when finished


class Project:
    def __init__(self, path):
        self.path = Path(path)
        if not (self.path / "project.yaml").is_file():
            raise FileNotFoundError(f"{self.path} is not a project: it has no project.yaml (see `oai-analysis init`)")
        self.settings = {**DEFAULT_SETTINGS, **config.load(self.path / "project.yaml")}
        config.check_keys(self.settings)
        self.retention = {**DEFAULT_RETENTION, **(self.settings["retention"] or {})}
        if self.retention.keys() != DEFAULT_RETENTION.keys() or not set(self.retention.values()) <= set(RETENTION):
            raise ValueError(f"retention takes the steps {tuple(DEFAULT_RETENTION)}, each one of {RETENTION}, "
                             f"not {self.settings['retention']!r}")
        storage = {**DEFAULT_SETTINGS["storage"], **(self.settings.get("storage") or {})}
        if storage["image_format"] not in IMAGE_FORMATS or storage["transform_format"] not in TRANSFORM_FORMATS:
            raise ValueError(f"storage formats must be image_format: {IMAGE_FORMATS}, "
                             f"transform_format: {TRANSFORM_FORMATS}, not {storage}")
        self.storage = storage
        if self.settings["workers"] != "auto" and (not isinstance(self.settings["workers"], int)
                                                   or self.settings["workers"] < 0):
            raise ValueError(f"workers must be auto or a whole number, not {self.settings['workers']!r}")
        self.longitudinal = longitudinal.settings(self.settings["longitudinal"])
        self.cases = _read_cases(self.path / "cases.csv", self.settings["data_root"] or self.path)

    # creating a project

    @classmethod
    def create(cls, path, cases=(), pipeline_config=None, data_root=None, retention=None) -> "Project":
        """
        Create a project folder. cases are dicts with the CASE_COLUMNS; inputs are relative to data_root
        (or to the project folder) unless absolute. A case listed more than once gets one input (see
        choose_series). pipeline_config is a config dict or YAML file (see config.py). retention changes what
        steps keep (see DEFAULT_RETENTION).
        """
        from oai_analysis.pipeline import OAPipeline

        path = Path(path)
        if (path / "project.yaml").exists():
            raise FileExistsError(f"{path} is already a project")
        cfg = config.load(pipeline_config) if pipeline_config is not None else {}
        settings = {
            **OAPipeline.from_config(cfg).config(),  # the full config, so every default is written down
            "data_root": str(data_root) if data_root is not None else cfg.get("data_root"),
            "workers": cfg.get("workers", DEFAULT_SETTINGS["workers"]),
            "retention": {**DEFAULT_RETENTION, **(cfg.get("retention") or {}), **(retention or {})},
            "storage": {**DEFAULT_SETTINGS["storage"], **(cfg.get("storage") or {})},
            "longitudinal": longitudinal.settings(cfg.get("longitudinal")),
        }
        path.mkdir(parents=True, exist_ok=True)
        (path / "project.yaml").write_text(config.dump(settings), encoding="utf-8")
        _write_cases(path / "cases.csv", choose_series(list(cases), data_root if data_root is not None else path))
        return cls(path)

    @classmethod
    def from_manifest(cls, path, manifest, data_root, patients=None, months=None, laterality=None,
                      pipeline_config=None) -> "Project":
        """
        Create a project from a knee-sarg manifest (patient_id, study_uid, vol_path, month, study_description).
        A case with several series gets one of them (see choose_series).
        """
        return cls.create(path, read_manifest(manifest, patients, months, laterality), pipeline_config, data_root)

    # cases and their folders

    def case_folder(self, case_id) -> Path:
        row = self.cases[case_id]
        patient = row.get("patient_id")
        if patient and case_id.startswith(f"{patient}_"):
            return self.path / "cases" / patient / case_id[len(patient) + 1:]
        return self.path / "cases" / case_id

    def case_info(self, case_id):
        from oai_analysis.stages import CaseInfo

        row = self.cases[case_id]
        return CaseInfo(self.input_path(case_id), row["laterality"], case_id, details=dict(row))

    def input_path(self, case_id) -> Path:
        path = Path(self.cases[case_id]["input"])
        if path.is_absolute():
            return path
        return Path(self.settings["data_root"] or self.path) / path

    def pipeline(self):
        from oai_analysis.pipeline import OAPipeline

        return OAPipeline.from_config(self.settings)

    # status

    def status(self, pipeline=None, case_ids=None) -> list[CaseStatus]:
        pipeline = pipeline or self.pipeline()
        wanted = list(case_ids or self.cases)
        knees = {self._knee(case_id) for case_id in wanted} - {None}
        # the other visits of the same knees too, to compare with
        statuses = {case_id: self.case_status(pipeline, case_id) for case_id in self.cases
                    if case_id in wanted or self._knee(case_id) in knees}
        self._compare_visits(statuses.values())
        return [statuses[case_id] for case_id in wanted]

    def _knee(self, case_id) -> tuple[str, str] | None:
        row = self.cases[case_id]
        return (row["patient_id"], row["laterality"]) if row.get("patient_id") else None

    def _compare_visits(self, statuses):
        """Review each finished case again, against the other finished visits of its knee (see longitudinal.py)."""
        knees = {}
        for s in statuses:
            if s.status in FINISHED and self._knee(s.case_id) is not None:
                knees.setdefault(self._knee(s.case_id), []).append(s)
        for visits in knees.values():
            for s in visits:
                review, s.knee_typical = longitudinal.review(s.qc, [o.qc for o in visits if o is not s],
                                                             self.longitudinal)
                _set_review(s, review)

    def case_status(self, pipeline, case_id) -> CaseStatus:
        folder = self.case_folder(case_id)
        steps = pipeline.steps()
        case_record = _read_json(folder / "case.json") or {}
        records, states, notes = {}, {}, {}
        for step in steps:
            record = _read_json(folder / step.folder / "provenance.json")
            if record is None:
                states[step.name] = MISSING
                continue
            records[step.name] = record
            if record["status"] != "complete":
                states[step.name] = STEP_FAILED
                continue
            inputs = _input_hashes(step, case_record.get("input_sha256"), records, pipeline.atlas_name)
            upstream_done = all(states.get(name) == DONE for name in step.inputs)
            if (upstream_done and inputs is not None
                    and provenance.fingerprint(step.stage, inputs) == record["fingerprint"]):
                states[step.name] = DONE
                if not _checked_now(step, record):
                    states[step.name] = STEP_OUTDATED
                    notes[step.name] = _what_changed_in_checks(step, record)
            else:
                states[step.name] = STEP_OUTDATED
                notes[step.name] = _what_changed(step, record, upstream_done, inputs)

        done_records = [records[name] for name, state in states.items() if state == DONE]
        latest = max(done_records, key=lambda r: r["finished"], default={})
        result = CaseStatus(case_id, NOT_STARTED, states,
                            duration_s=round(sum(r.get("duration_s", 0) for r in done_records), 1),
                            last_run_s=round(sum(r.get("duration_s", 0) for r in done_records
                                                 if r.get("run_id") == latest.get("run_id")), 1),
                            finished=latest.get("finished"))
        described = {s.name: s.description for s in steps}
        if _is_running(folder):
            marker = _read_json(folder / "running.json")
            step = marker.get("step")
            result.status, result.note = RUNNING, f"Running {step}" if step else "Waiting for its turn"
            return result
        failed = [name for name, state in states.items() if state == STEP_FAILED]
        outdated = [name for name, state in states.items() if state == STEP_OUTDATED]
        if failed:
            result.status, result.failed_step = FAILED, failed[0]
            result.note = f'Failed at "{described[failed[0]]}": {records[failed[0]].get("error", "unknown error")}'
        elif outdated:
            result.status, result.note = OUTDATED, notes[outdated[0]]
        elif all(state == DONE for state in states.values()):
            result.qc = {name: records[name].get("qc", []) for name in states}
            _set_review(result, {name: [f for f in findings if f["severity"] == "review"]
                                 for name, findings in result.qc.items()})
        elif any(state == DONE for state in states.values()):
            missing = next(name for name, state in states.items() if state == MISSING)
            result.status, result.note = INCOMPLETE, f'Stopped before "{described[missing]}"; run again to finish'
        return result

    def select(self, statuses, failed=False, stale=False, failed_at=None, needs_review=False) -> list[CaseStatus]:
        """The statuses matching the selectors; with none given, all of them."""
        wanted = set()
        if failed:
            wanted.add(FAILED)
        if stale:
            wanted.add(OUTDATED)
        if needs_review:
            wanted.add(NEEDS_REVIEW)
        selected = [s for s in statuses if not wanted or s.status in wanted]
        if failed_at:
            selected = [s for s in selected if s.failed_step == failed_at]
        return selected

    def write_index(self, statuses):
        import pyarrow as pa
        import pyarrow.parquet as pq

        rows = []
        for s in statuses:
            row = self.cases[s.case_id]
            rows.append({"case_id": s.case_id, "patient_id": row.get("patient_id") or None,
                         "month": int(row["month"]) if row.get("month") else None,
                         "laterality": row["laterality"], "status": s.status, "failed_step": s.failed_step,
                         "note": s.note, **{f"step_{name}": state for name, state in s.steps.items()},
                         "review": [message for messages in s.review.values() for message in messages],
                         "times_over_limit": s.times_over_limit, "knee_typical": s.knee_typical,
                         "duration_s": s.duration_s, "finished": s.finished})
        temporary = self.path / "index.parquet.tmp"
        pq.write_table(pa.Table.from_pylist(rows), temporary)
        os.replace(temporary, self.path / "index.parquet")
        # the cases to look at, the worst first: by how far past its limit their worst flag is
        review = sorted((r for r in rows if r["status"] == NEEDS_REVIEW), key=lambda r: -(r["times_over_limit"] or 0))
        temporary = self.path / "needs_review.csv.tmp"
        with open(temporary, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["case_id", "patient_id", "month", "laterality", "times_over_limit", "flags", "note",
                             "review"])
            for r in review:
                times = r["times_over_limit"]
                writer.writerow([r["case_id"], r["patient_id"], r["month"], r["laterality"],
                                 "" if times is None else round(times, 2), len(r["review"]), r["note"],
                                 "; ".join(r["review"])])
        os.replace(temporary, self.path / "needs_review.csv")

    # running

    def run(self, case_ids=None, from_step=None, pipeline=None, workers=None, echo=None) -> list[CaseStatus]:
        """
        Process the cases (default: all) that are not up to date, skipping the steps that are.
        from_step reruns that step and every step that depends on it. workers (default: from project.yaml) is the
        number of CPU worker processes, "auto" for as many as the CPUs allow, or 0 to run everything in this
        process, one case after another.
        """
        echo = echo or (lambda text, console=sys.stdout: print(text, file=console, flush=True))
        pipeline = pipeline or self.pipeline()
        workers = self.settings["workers"] if workers is None else workers
        case_ids = list(case_ids or self.cases)
        unknown = [c for c in case_ids if c not in self.cases]
        if unknown:
            raise KeyError(f"Not in cases.csv: {', '.join(unknown)}")
        if from_step is not None:
            _steps_from(pipeline, from_step)  # check the name

        statuses = {s.case_id: s for s in self.status(pipeline)}
        todo = [c for c in case_ids if statuses[c].status != RUNNING
                and (from_step is not None or statuses[c].status not in FINISHED)]
        running = [c for c in case_ids if statuses[c].status == RUNNING]

        run_id = datetime.datetime.now().strftime("%Y-%m-%dT%H%M%S")
        log = _RunLog(self.path / "logs", run_id, echo)
        log.summary(f"Run started {datetime.datetime.now():%Y-%m-%d %H:%M} on {_host()}, "
                    f"oai-analysis {provenance.software()['oai-analysis']}, config project.yaml")
        log.summary(f"{_cases(len(case_ids))} selected ({len(todo)} to do, "
                    f"{len(case_ids) - len(todo) - len(running)} already done"
                    + (f", {len(running)} running in another process" if running else "") + ").")
        with open(self.path / "runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"run_id": run_id, "started": provenance.now(), "command": " ".join(sys.argv),
                                "cases": len(case_ids), "to_do": len(todo), "from_step": from_step,
                                "workers": workers, "software": provenance.software()}) + "\n")

        visits = {}  # knee -> its case ids
        for case_id in self.cases:
            visits.setdefault(self._knee(case_id) or case_id, []).append(case_id)
        index_written = [time.monotonic()]

        def case_finished(case_id):
            statuses[case_id] = status = self.case_status(pipeline, case_id)
            # this visit can change how the knee's others compare
            self._compare_visits([statuses[c] for c in visits[self._knee(case_id) or case_id]])
            log.summary(_summary_line(status))
            if time.monotonic() - index_written[0] > 60:  # rewriting it after every case is slow in a large project
                self.write_index(statuses.values())
                index_written[0] = time.monotonic()

        try:
            # what the stages print, warnings included, goes to the full log
            with contextlib.redirect_stdout(_LogWriter(log)), contextlib.redirect_stderr(_LogWriter(log)):
                self.work(pipeline, todo, from_step, run_id, workers, log, case_finished)
        except KeyboardInterrupt:
            log.summary("Run stopped by the user. Run again to continue where it stopped.")
            raise
        finally:
            counts = {}
            for case_id in todo:
                counts[statuses[case_id].status] = counts.get(statuses[case_id].status, 0) + 1
            log.summary(f"Run finished {datetime.datetime.now():%H:%M}: "
                        + (", ".join(f"{n} {status}" for status, n in counts.items()) or "nothing to do")
                        + f". Details: logs/{run_id}.log")
            self.write_index(statuses.values())
            log.close()
        return [statuses[c] for c in case_ids]

    def work(self, pipeline, case_ids, from_step, run_id, workers, log, case_finished):
        """Run the cases in worker processes (see parallel.py), or with workers=0 in this process, one by one."""
        from oai_analysis import parallel

        if not case_ids:
            return
        pipeline.device = check_device(pipeline.device)
        rerun = _steps_from(pipeline, from_step) if from_step is not None else set()
        heartbeat = _Heartbeat(log.progress, run_id)
        heartbeat.start()
        try:
            if workers:
                parallel.run(self, pipeline, case_ids, rerun, run_id, workers, log.progress, log.write, heartbeat,
                             case_finished)
                return
            pipeline.setup()
            for case_id in case_ids:
                case = _CaseRunner(self, pipeline, case_id, run_id, rerun, log.progress, heartbeat)
                for step in pipeline.steps():
                    if case.needs(step):
                        case.run_step(step)
                case.finish()
                case_finished(case_id)
        finally:
            heartbeat.stop()

    def _new_record(self, step, pipeline, inputs, records, run_id) -> dict:
        input_paths = {f"{name}/{out}": f"{records[name]['folder']}/{o['path']}"  # relative to the case folder
                       for name in step.inputs for out, o in records[name]["outputs"].items()}
        return {
            "step": step.name,
            "folder": step.folder,
            "implementation": step.stage.name,
            "implementation_version": step.stage.version,
            "status": "running",
            "params": config.stage_to_dict(step.stage),
            "weights": step.stage.weights(),
            "inputs": {key: {"sha256": sha, **({"path": input_paths[key]} if key in input_paths else {})}
                       for key, sha in inputs.items()},
            "fingerprint": provenance.fingerprint(step.stage, inputs),
            "software": provenance.software(),
            "environment": provenance.environment(pipeline.device, pipeline.seed, pipeline.deterministic),
            "run_id": run_id,
            "qc": [],
            "started": provenance.now(),
        }

    def _save(self, step, values, step_folder) -> dict:
        """Write outputs into the step folder; return their file names and hashes."""
        saved = {}
        for name, value in values.items():
            if step.stage.kind == "biomarker_extractor":
                filename = name  # biomarker outputs are named with their file names
            else:
                filename = name + io.extension(value, "." + self.storage["image_format"],
                                               "." + self.storage["transform_format"])
            path = step_folder / filename
            io.write(value, path, compression=True)
            saved[name] = {"path": filename, "sha256": provenance.sha256_file(path)}
        return saved

    def retention_of(self, step) -> str:
        return self.retention[step.name.split("/")[0]]  # one setting for all the biomarkers

    def _prune(self, steps, folder):
        """Delete the outputs of the steps whose retention is delete, but not their provenance."""
        for step in steps:
            if self.retention_of(step) != "delete":
                continue
            for path in (folder / step.folder).iterdir():
                if path.name != "provenance.json":
                    path.unlink()


def check_device(device) -> str:
    """The device to run on. Refuses to fall back to the CPU when a GPU was asked for, or none was named."""
    import torch

    if device in (None, "auto"):
        if torch.cuda.is_available():
            return "cuda"
        raise DeviceError("No CUDA GPU is available. To run on the CPU (much slower), set `device: cpu` "
                          "in project.yaml.")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise DeviceError(f"project.yaml asks for device {device}, but no CUDA GPU is available.")
    return device


def read_manifest(manifest, patients=None, months=None, laterality=None) -> list[dict]:
    """Cases from a knee-sarg manifest CSV (patient_id, study_uid, vol_path, month, study_description)."""
    patients = {str(p) for p in patients} if patients else None
    months = {int(m) for m in months} if months else None
    cases = []
    with open(manifest, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            side = row["study_description"].rsplit("^", 1)[-1].lower()
            month = int(row["month"])
            if ((patients and row["patient_id"] not in patients) or (months is not None and month not in months)
                    or (laterality and side != laterality) or side not in ("left", "right")):
                continue
            cases.append({"case_id": f"{row['patient_id']}_{month:02d}M_{side.upper()}",
                          "patient_id": row["patient_id"], "month": month, "laterality": side,
                          "input": row["vol_path"]})
    return cases


def choose_series(cases, data_root) -> list[dict]:
    """
    One row per case_id. When a case has several inputs (e.g. a repeated scan), keep the one with the most voxels,
    then the one acquired last (a scan is usually repeated because the first one had a problem), and warn.
    Inputs are relative to data_root unless absolute.
    """
    by_id = {}
    for case in cases:
        by_id.setdefault(case["case_id"], []).append(case)
    chosen = {}
    for case_id, rows in by_id.items():
        if len(rows) == 1:
            chosen[case_id] = rows[0]
            continue
        keys, unreadable = [], []
        for position, row in enumerate(rows):
            try:
                voxels, acquired = io.size_and_acquisition(Path(data_root or ".") / row["input"])
            except Exception:  # e.g. data_root not mounted; the row can still be chosen
                voxels, acquired = -1, None
                unreadable.append(row["input"])
            keys.append((voxels, acquired or ("", 0.0), position))  # the last row wins a tie
        best = max(range(len(rows)), key=keys.__getitem__)
        if unreadable:
            reason = f"could not read {', '.join(unreadable)}"
        elif len({k[0] for k in keys}) > 1:
            reason = f"most voxels: {keys[best][0]}"
        elif keys[best][1][0]:
            reason = "acquired last"
        else:
            reason = "no acquisition time, so the last one listed"
        chosen[case_id] = rows[best]
        skipped = [r["input"] for i, r in enumerate(rows) if i != best]
        warnings.warn(f"{case_id} has {len(rows)} series; using {rows[best]['input']} ({reason}), "
                      f"skipping {', '.join(skipped)}", stacklevel=2)
    return list(chosen.values())


def _steps_from(pipeline, from_step) -> set[str]:
    """The step and every step that reads its outputs, directly or not."""
    steps = pipeline.steps()
    names = [s.name for s in steps]
    if from_step not in names:
        raise ValueError(f"No step named {from_step!r}. Steps: {', '.join(names)}")
    rerun = {from_step}
    for step in steps:  # steps are in order, so one pass finds everything downstream
        if rerun & set(step.inputs):
            rerun.add(step.name)
    return rerun


def _input_hashes(step, input_sha256, records, atlas_name) -> dict[str, str] | None:
    """The hashes a step's fingerprint covers; None while a step it reads has no outputs."""
    inputs = {"atlas": f"{atlas_name}:{provenance.atlas_sha256(atlas_name)}"}
    if not step.inputs:
        if input_sha256 is None:
            return None
        inputs["input"] = input_sha256
    for name in step.inputs:
        record = records.get(name)
        if record is None or record["status"] != "complete":
            return None
        inputs.update({f"{name}/{out}": o["sha256"] for out, o in record["outputs"].items()})
    return inputs


def _what_changed(step, record, upstream_done, inputs) -> str:
    """Why a finished step is no longer up to date, in plain words."""
    stage = step.stage
    if record["implementation"] != stage.name:
        return f"{stage.kind} changed {record['implementation']} -> {stage.name}"
    if record["implementation_version"] != stage.version:
        return f"{stage.name} was updated to version {stage.version}"
    old_params = {k: v for k, v in record["params"].items() if k != "name"}
    new_params = config.stage_to_dict(stage)
    changed = [f"{stage.kind}.{k} changed {old_params.get(k)} -> {v}" for k, v in new_params.items()
               if k != "name" and k not in stage.performance_params and old_params.get(k) != v]
    if changed:
        return "; ".join(changed)
    if record.get("weights") != stage.weights():
        return f"{stage.name} uses different weights"
    if not upstream_done:
        return f'redo after an earlier step ("{step.description}" reads its outputs)'
    if inputs is not None and inputs == {key: value["sha256"] for key, value in record.get("inputs", {}).items()}:
        return "oai-analysis now fingerprints this step differently; redo it to be sure"
    return "its inputs changed"


def _check_params(stage) -> dict:
    """The values of the stage's check_params, as they are written to provenance.json."""
    params = config.stage_to_dict(stage)
    return {name: params[name] for name in stage.check_params}


def _checked_now(step, record) -> bool:
    """Whether the step's findings come from its stage's current checks."""
    # a stage without thresholds (check_params) has findings without limits, of any format
    return (record.get("check_params") == _check_params(step.stage)
            and (record.get("checks_format") == CHECKS_FORMAT or not step.stage.check_params))


def _what_changed_in_checks(step, record) -> str:
    old = record.get("check_params")
    if old is None:
        return "not checked yet; run again to check"
    changed = [f"{step.stage.kind}.{k} changed {old.get(k)} -> {v}" for k, v in _check_params(step.stage).items()
               if old.get(k) != v]
    return "; ".join(changed or ["its checks changed"]) + "; run again to recheck"


def _set_review(status, flags):
    """Set a finished case's status from its review flags (finding dicts) by step; the note tells the worst one."""
    status.review = {name: [f["message"] for f in findings] for name, findings in flags.items() if findings}
    worst_first = sorted((f for findings in flags.values() for f in findings),
                         key=lambda f: -(qc.times_over_limit(f) or 0))
    if worst_first:
        status.status, status.times_over_limit = NEEDS_REVIEW, qc.times_over_limit(worst_first[0])
        others = len(worst_first) - 1
        status.note = worst_first[0]["message"] + (f" (and {others} more)" if others else "")
    else:
        status.status, status.note, status.times_over_limit = SUCCEEDED, "", None


def _summary_line(status) -> str:
    time_text = datetime.datetime.now().strftime("%H:%M")
    if status.status == SUCCEEDED:
        if status.last_run_s == status.duration_s:
            return f"[{time_text}] {status.case_id:<20} Succeeded in {_duration(status.duration_s)}."
        return (f"[{time_text}] {status.case_id:<20} Succeeded in {_duration(status.last_run_s)} "
                f"({_duration(status.duration_s)} including earlier runs).")
    if status.status == NEEDS_REVIEW:
        messages = [message for messages in status.review.values() for message in messages]
        return f"[{time_text}] {status.case_id:<20} Needs Review: {'; '.join(messages)}."
    if status.status == FAILED:
        return (f"[{time_text}] {status.case_id:<20} {status.note}. Earlier steps are kept; rerun with "
                f"--cases {status.case_id} --from {status.failed_step}")
    return f"[{time_text}] {status.case_id:<20} {status.status}. {status.note}"


def _cases(count) -> str:
    return f"{count} case" if count == 1 else f"{count} cases"


def _duration(seconds) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    return f"{minutes}m{seconds:02d}s" if minutes else f"{seconds}s"


def _host():
    import platform

    return platform.node()


def _is_running(folder) -> bool:
    """Whether a run is processing the case: its marker is fresh, and its process is alive if it is on this host."""
    marker = _read_json(folder / "running.json")
    if marker is None or time.time() - marker.get("heartbeat", 0) >= RUNNING_TIMEOUT_SECONDS:
        return False
    return marker.get("host") != _host() or _process_alive(marker.get("pid"))


def _process_alive(pid) -> bool:
    if not pid:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        exit_code = ctypes.c_ulong()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
        kernel32.CloseHandle(handle)
        return exit_code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read_json(path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _write_json(path, value):
    """Write the file completely or not at all, so a killed run never leaves half a provenance record."""
    temporary = Path(f"{path}.tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
    os.replace(temporary, path)


def _read_cases(path, data_root) -> dict[str, dict]:
    cases = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row = {k: (v or "").strip() for k, v in row.items()}
            if row["laterality"] not in ("left", "right"):
                raise ValueError(f"{path}: case {row['case_id']} has laterality {row['laterality']!r}")
            cases.append(row)
    if len({row["case_id"] for row in cases}) < len(cases):  # a case_id that appears twice gets one input
        cases = choose_series(cases, data_root)
    return {row["case_id"]: row for row in cases}


def _write_cases(path, cases):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CASE_COLUMNS)
        writer.writeheader()
        for case in cases:
            writer.writerow({column: case.get(column, "") for column in CASE_COLUMNS})


class _RunLog:
    """logs/RUN_ID.log gets everything; logs/RUN_ID.summary.txt and the console get the plain-English lines."""

    def __init__(self, folder, run_id, echo):
        folder.mkdir(parents=True, exist_ok=True)
        self.echo = echo
        self.log = open(folder / f"{run_id}.log", "a", encoding="utf-8")
        self.summary_file = open(folder / f"{run_id}.summary.txt", "a", encoding="utf-8")
        self._lock = threading.Lock()  # in a parallel run, the workers' messages arrive in another thread

    def write(self, text):
        with self._lock:
            self.log.write(text)
            self.log.flush()

    def progress(self, text):
        self.write(f"[{datetime.datetime.now():%H:%M:%S}] {text}\n")
        self.echo(f"  {text}")

    def summary(self, text):
        self.write(text + "\n")
        self.summary_file.write(text + "\n")
        self.summary_file.flush()
        self.echo(text)

    def close(self):
        self.log.close()
        self.summary_file.close()


class _CaseRunner:
    """Runs the steps of one case, keeping their outputs in memory for the steps that follow."""

    def __init__(self, project, pipeline, case_id, run_id, rerun, progress, heartbeat, checks=True):
        from oai_analysis.stages import CaseArtifacts

        self.project, self.pipeline, self.case_id, self.run_id = project, pipeline, case_id, run_id
        self.rerun, self.progress, self.heartbeat = rerun, progress, heartbeat
        self.checks = checks  # False leaves the checks and thumbnails to whoever loads the outputs next
        self.folder = project.case_folder(case_id)
        self.folder.mkdir(parents=True, exist_ok=True)
        case = project.case_info(case_id)
        case_record = _read_json(self.folder / "case.json") or {}
        # compared as paths: the same input reads /mnt/... on Linux and \mnt\... on Windows
        if Path(case_record.get("input", "")) != Path(case.input) or not case_record.get("input_sha256"):
            progress(f"{case_id}: hashing the input")
            case_record = {**project.cases[case_id], "input": str(case.input),
                           "input_sha256": provenance.sha256_path(case.input)}
            _write_json(self.folder / "case.json", case_record)
        self.input_sha256 = case_record["input_sha256"]
        self.result = CaseArtifacts(case=case, atlas=pipeline.atlas)
        self.steps = {step.name: step for step in pipeline.steps()}
        self.records = {}  # step name -> provenance of a finished step
        self.loaded = set()  # steps whose outputs are in self.result
        self.failed = False
        heartbeat.add(case_id, self.folder / "running.json")

    def needs(self, step, recheck=True) -> bool:
        """
        Whether the step has to run. Call it for every step, in order; it remembers the steps that are done.
        recheck=False leaves outdated checks for later.
        """
        if self.failed:
            return False
        record = _read_json(self.folder / step.folder / "provenance.json")
        inputs = self._input_hashes(step)
        if (step.name not in self.rerun and record is not None and record["status"] == "complete"
                and inputs is not None and provenance.fingerprint(step.stage, inputs) == record["fingerprint"]):
            self.records[step.name] = record
            if recheck and not _checked_now(step, record):
                self._recheck(step, record)
            return False
        return True

    def remake_deleted(self, later):
        """
        Make again the deleted outputs (see retention) that the later steps will read. In a parallel run they run
        in another process, which may not have set up the stages that made them, e.g. the networks.
        """
        wanted = [name for step in later if self.needs(step, recheck=False) for name in step.inputs]
        later_names, seen = {step.name for step in later}, set()
        while wanted and not self.failed:
            name = wanted.pop()
            if name in seen or name not in self.records or self._saved(name):
                continue
            seen.add(name)
            if name in later_names:  # done, but deleted: when it runs again, it reads its own inputs
                wanted.extend(self.steps[name].inputs)
            else:
                self.run_step(self.steps[name])

    def _saved(self, name) -> bool:
        step = self.steps[name]
        return all((self.folder / step.folder / o["path"]).is_file() for o in self.records[name]["outputs"].values())

    def _recheck(self, step, record):
        """
        Check a finished step again, e.g. with new thresholds: from the measures in its provenance when the stage
        can judge them, otherwise from its outputs (made again if retention deleted them).
        """
        findings = step.stage.judge(record["measures"]) if "measures" in record else None
        if findings is None and not all(self._load(name) for name in (*step.inputs, step.name)):
            return
        self.progress(f"{self.case_id}: checking {step.description}")
        try:
            self._check(step, record, findings)
        except Exception as e:
            self._record_error(record, e)
        if step.name in self.loaded:
            self._thumbnails(step, only_missing=True)
        _write_json(self.folder / step.folder / "provenance.json", record)
        if record["status"] != "complete":
            self.failed = True
            del self.records[step.name]

    def _check(self, step, record, findings=None):
        """
        Record the findings of the stage's checks: the given ones, or those on the outputs in self.result, with
        what the stage measured. A "fail" finding fails the step.
        """
        if findings is None:
            measures = step.stage.measure(self.result)
            if measures is None:
                findings = step.stage.check(self.result)
            else:
                record["measures"] = measures
                findings = step.stage.judge(measures)
        record["qc"] = [dataclasses.asdict(f) for f in findings]
        record["check_params"] = _check_params(step.stage)
        record["checks_format"] = CHECKS_FORMAT
        failures = [f.message for f in findings if f.severity == "fail"]
        if failures:
            record.update(status="failed", error="; ".join(failures))
        for finding in findings:
            print(f"{step.name} check, {finding.severity}: {finding.message}", flush=True)

    def _thumbnails(self, step, only_missing=False):
        """Write the pictures of what the step made (see thumbnails.py). A problem here is only logged."""
        from oai_analysis import thumbnails

        make = thumbnails.BY_STEP.get(step.name)
        folder = self.folder / "thumbnails"
        if make is None or (only_missing and folder.is_dir() and any(folder.glob(f"{step.name}_*"))):
            return
        try:
            folder.mkdir(exist_ok=True)
            for name, png in make(self.result).items():
                (folder / f"{step.name}_{name}").write_bytes(png)
        except Exception:
            print(f"Could not make the thumbnails of {step.description}:\n{traceback.format_exc()}", flush=True)

    @staticmethod
    def _record_error(record, error):
        record.update(status="failed", error=f"{type(error).__name__}: {error}".strip(),
                      traceback="".join(traceback.format_exception(error)))
        print(record["traceback"], flush=True)

    def _load(self, name) -> bool:
        """Put the outputs of a finished step in memory: read them, or run the step again if they were deleted."""
        if name in self.loaded:
            return True
        step = self.steps[name]
        if self._saved(name):
            files = {out: self.folder / step.folder / o["path"] for out, o in self.records[name]["outputs"].items()}
            self.pipeline.load_step(step, self.result, files)
            self.loaded.add(name)
            return True
        return self.run_step(step)

    def run_step(self, step) -> bool:
        """
        Run the step; save its outputs, or the exception that failed it, and its provenance. Returns whether it
        worked.
        """
        from oai_analysis.pipeline import GPU_STEPS, release_gpu_memory

        if not all(self._load(name) for name in step.inputs):
            return False
        record = self.project._new_record(step, self.pipeline, self._input_hashes(step), self.records, self.run_id)
        step_folder = self.folder / step.folder
        shutil.rmtree(step_folder, ignore_errors=True)
        step_folder.mkdir(parents=True)
        self.progress(f"{self.case_id}: {step.description}")
        self.heartbeat.set_step(self.case_id, step.description)
        start = time.perf_counter()
        try:
            outcome = self.pipeline.run_step(step, self.result)
        except Exception as e:
            outcome = e
        if step.name in GPU_STEPS:
            release_gpu_memory()  # room for the other network
        if not isinstance(outcome, Exception):
            try:
                record["outputs"] = self.project._save(step, outcome.outputs, step_folder)
                if self.project.retention_of(step) == "keep_all":
                    record["intermediates"] = self.project._save(step, outcome.intermediates, step_folder)
                if step.name == "preprocess" and self.project.retention["input"] == "keep":
                    (self.folder / "00_input").mkdir(exist_ok=True)
                    io.write(self.result.input_image, self.folder / "00_input" / "input.nrrd", compression=True)
                record["status"] = "complete"
                if self.checks:
                    self._check(step, record)
            except Exception as e:
                outcome = e
        if isinstance(outcome, Exception):
            self._record_error(record, outcome)
        elif self.checks:
            self._thumbnails(step)
        record["finished"] = provenance.now()
        record["duration_s"] = round(time.perf_counter() - start, 1)
        _write_json(step_folder / "provenance.json", record)
        if record["status"] != "complete":
            self.failed = True
            return False
        self.records[step.name] = record
        self.loaded.add(step.name)
        return True

    def finish(self):
        if not self.failed:
            self.project._prune(self.steps.values(), self.folder)
        self.heartbeat.remove(self.case_id)
        self.result = None  # free the memory before the next case

    def _input_hashes(self, step):
        return _input_hashes(step, self.input_sha256, self.records, self.pipeline.atlas_name)


class _LogWriter:
    """Sends what the stages print to the full log of the run, rather than the console."""

    def __init__(self, log):
        self.log = log

    def write(self, text):
        self.log.write(text)
        return len(text)

    def flush(self):
        pass


class _Heartbeat(threading.Thread):
    """Keeps running.json fresh in the folders of the cases being processed, and says when a step takes long."""

    def __init__(self, progress, run_id):
        super().__init__(daemon=True)
        self.progress, self.run_id = progress, run_id
        # case_id -> [its running.json, the step it is on (None while it waits), when that started, when last said]
        self.cases = {}
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

    def add(self, case_id, marker):
        with self._lock:
            marker.parent.mkdir(parents=True, exist_ok=True)
            self.cases[case_id] = [marker, None, 0.0, 0.0]
            self._beat(case_id)

    def remove(self, case_id):
        with self._lock:
            if case_id in self.cases:
                self.cases.pop(case_id)[0].unlink(missing_ok=True)

    def set_step(self, case_id, step):
        """step: the description of the step the case is on, or None while it waits."""
        with self._lock:
            if case_id in self.cases:
                self.cases[case_id][1:] = [step, time.time(), time.time()]
                self._beat(case_id)

    def _beat(self, case_id):
        marker, step = self.cases[case_id][:2]
        _write_json(marker, {"pid": os.getpid(), "host": _host(), "run_id": self.run_id, "case_id": case_id,
                             "step": step, "heartbeat": time.time()})

    def run(self):
        while not self._stop_event.wait(HEARTBEAT_SECONDS):
            with self._lock:
                for case_id, entry in self.cases.items():
                    self._beat(case_id)
                    _, step, started, said = entry
                    if step is not None and time.time() - said >= PROGRESS_EVERY_SECONDS:
                        self.progress(f"{case_id}: still working on {step} ({(time.time() - started) / 60:.0f} min)")
                        entry[3] = time.time()

    def stop(self):
        self._stop_event.set()

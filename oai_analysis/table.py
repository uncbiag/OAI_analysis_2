"""
A table for statistics: one row per knee and visit (a case), with the OAI's non-imaging data about that knee and
visit, the case's status, and the thickness of each cartilage subregion (see regions.py).

`oai-analysis table PROJECT` writes it to PROJECT/knees.parquet, and what each column holds to
PROJECT/knees_columns.csv. With pandas:

    knees = pd.read_parquet("PROJECT/knees.parquet")
    women_in_70s = knees.query("sex == 'F' and 70 <= age < 80 and status == 'Succeeded'")

The non-imaging columns are a curated set (CURATED) from the OAI tables of the NIMH Data Archive (NDA), as
distributed in DATA_ROOT/OAINonImaging. Any other column of them joins on the same keys: read_nda gives one row
per patient and visit, and side for a knee's table:

    moaks = read_nda("O:/OAI/OAINonImaging/mrisemiquant01.txt")
    knees = knees.merge(moaks[["patient_id", "visit", "side", "mbmstmc"]], on=["patient_id", "visit", "side"],
                        how="left")
"""
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from oai_analysis import regions
from oai_analysis.atlas import STRUCTURES

VISITS = {0: "V00", 12: "V01", 18: "V02", 24: "V03", 30: "V04", 36: "V05", 48: "V06", 60: "V07", 72: "V08",
          84: "V09", 96: "V10", 108: "V11"}  # the OAI's visit codes, by month
# name: (NDA table, its column or the right and left knees' columns, the visit, description). The visit is the
# case's ("visit"), the baseline ("V00"), or any (None) for what does not change
CURATED = {
    "sex": ("enrollee01", "gender", "V00", "Sex: F or M"),
    "race": ("enrollee01", "race", "V00", "Race"),
    "ethnicity": ("enrollee01", "ethnicity", "V00", "Ethnicity"),
    "cohort": ("enrollee01", "e_cohort", "V00", "OAI subcohort: progression, incidence, or control (non-exposed)"),
    "site": ("enrollee01", "site", "V00", "Clinic site, A to E"),
    "age": ("enrollee01", "interview_age", "visit", "Age at the visit (years)"),
    "bmi": ("oscf01", "bmi", "visit", "Body mass index (kg/m²); the NDA tables have none at baseline"),
    "weight": ("oscf01", "weight_met", "visit", "Weight (kg)"),
    "education": ("oscf01", "edcv", "V00", "Education, from 0 (less than high school) to 5 (graduate degree)"),
    "smoker": ("clinoq01", "smknow", "visit", "Smokes cigarettes now: 1 yes, 0 no"),
    "comorbidity": ("clinoq01", "comorb", "visit", "Charlson comorbidity score"),
    "pase": ("pase01", "pase", "visit", "Physical Activity Scale for the Elderly"),
    "cesd": ("ces_d01", "cesd_score", "visit", "CES-D depression score (0-60)"),
    "koos_qol": ("koos01", "koosqol", "visit", "KOOS quality of life (0-100, 100 is best)"),
    "koos_sport": ("koos01", "koosfsr", "visit", "KOOS function in sport and recreation (0-100, 100 is best)"),
    "pain_medication": ("oscf01", "kpmedcv", "visit", "Took medication for knee pain on most days of a month in the "
                                                       "past year: 1 yes, 0 no"),
    "pain_nrs": ("koos01", ("p7rkrcv", "p7lkrcv"), "visit", "Knee pain severity in the past 7 days (0-10)"),
    "koos_pain": ("koos01", ("kooskpr", "kooskpl"), "visit", "KOOS knee pain (0-100, 100 is best)"),
    "koos_symptoms": ("koos01", ("koosymr", "koosyml"), "visit", "KOOS knee symptoms (0-100, 100 is best)"),
    "womac_pain": ("womac01", ("womkpr", "womkpl"), "visit", "WOMAC knee pain (0-20, 20 is worst)"),
    "womac_stiffness": ("womac01", ("womstfr", "womstfl"), "visit", "WOMAC knee stiffness (0-8, 8 is worst)"),
    "womac_function": ("womac01", ("womadlr", "womadll"), "visit", "WOMAC knee disability (0-68, 68 is worst)"),
    "womac_total": ("womac01", ("womtsr", "womtsl"), "visit", "WOMAC total (0-96, 96 is worst)"),
    "kl": ("kxrsq01", "xrkl", "visit", "Kellgren-Lawrence grade (0-4) of the knee X-ray; the NDA tables have it at "
                                       "baseline and 12 months"),
    "kl_baseline": ("kxrsq01", "xrkl", "V00", "Kellgren-Lawrence grade (0-4) at baseline"),
    "jsn_medial": ("kxrsq01", "xrjsm", "visit", "Medial joint space narrowing, OARSI grade (0-3)"),
    "jsn_lateral": ("kxrsq01", "xrjsl", "visit", "Lateral joint space narrowing, OARSI grade (0-3)"),
    "mjsw_medial": ("kxrqjsw01", "mcmjsw", "visit", "Medial minimum joint space width on the knee X-ray (mm)"),
    "fta": ("xrayal01", "ftangle", "visit", "Femorotibial angle on the knee X-ray (degrees)"),
    "hka": ("xrayal01", "hkangle", "visit", "Hip-knee-ankle angle on the full-limb X-ray (degrees)"),
    "fnih_group": ("obcfnih01", "grouptype", None, "Group in the FNIH OA Biomarkers Consortium study (600 knees)"),
    "tkr_type": ("outcome01", ("rktlpr", "lktlpr"), None, "Knee replacement during the OAI's follow-up: total or "
                                                          "partial"),
    "tkr_years": ("outcome01", ("rkdays", "lkdays"), None, "Years from this MRI to the knee's replacement "
                                                           "(negative: after it)"),
    "enrolled": ("enrollee01", "interview_date", "V00", None),  # for tkr_years
}
CODES = {"cohort": {1: "progression", 2: "incidence", 3: "control"}, "tkr_type": {1: "total", 2: "partial"}}
REGION_NAMES = {"FC": "femoral cartilage", "TC": "tibial cartilage", "TrF": "trochlea", "MT": "medial tibia",
                "LT": "lateral tibia", "cMF": "weight-bearing medial femur", "cLF": "weight-bearing lateral femur",
                "pMF": "posterior medial femur", "pLF": "posterior lateral femur",
                "MFTC": "medial femorotibial compartment: MT's plus cMF's",
                "LFTC": "lateral femorotibial compartment: LT's plus cLF's"}
PARTS = {"c": "central", "a": "anterior", "p": "posterior", "e": "external", "i": "internal"}
# the measures, as Eckstein and Wirth (2011) name them (see regions.py)
STATISTICS = {"mean": "Mean thickness of the {}, denuded areas as 0 (ThCtAB.Me, mm)",
              "miv": f"Mean thickness of the thinnest {regions.EXTREME_SHARE:.0%} of the {{}} (Miv, mm)",
              "mav": f"Mean thickness of the thickest {regions.EXTREME_SHARE:.0%} of the {{}} (Mav, mm)",
              "denuded": f"Percentage of the {{}} with less than {regions.DENUDED_MM} mm of cartilage (dAB%)"}


def write(project, source=None, pipeline=None, echo=print) -> Path:
    """
    Write PROJECT/knees.parquet and PROJECT/knees_columns.csv, with the curated columns from the NDA tables in
    source (default: DATA_ROOT/OAINonImaging; left out when there are none). pipeline replaces the project's, as in
    Project.run. Returns the table's path.
    """
    from oai_analysis.project import DONE, STEP_OUTDATED

    pipeline = pipeline or project.pipeline()
    statuses = project.status(pipeline)
    knees = pd.DataFrame({
        "case_id": [s.case_id for s in statuses],
        "patient_id": [project.cases[s.case_id].get("patient_id") or None for s in statuses],
        "month": [int(m) if (m := project.cases[s.case_id].get("month")) else None for s in statuses],
        "side": [project.cases[s.case_id]["laterality"] for s in statuses],
        "exam_date": pd.to_datetime([_exam_date(project.cases[s.case_id]["input"]) for s in statuses]),
        "status": [s.status for s in statuses],
        "review": ["; ".join(m for messages in s.review.values() for m in messages) or None for s in statuses]})
    knees.insert(3, "visit", knees.month.map(VISITS))
    columns = [("case_id", "Case ID", "cases.csv"), ("patient_id", "OAI participant ID", "cases.csv"),
               ("month", "Months since baseline", "cases.csv"),
               ("visit", "OAI visit code: V00 baseline, V01 12 months, V03 24 months, ...", "month"),
               ("side", "Knee: left or right", "cases.csv"),
               ("exam_date", "Date of the MRI, from its folder", "cases.csv"),
               ("status", "Processing status (see oai-analysis status)", "project"),
               ("review", "What a Needs Review case's sanity checks flagged", "project")]

    if source is None and project.settings.get("data_root"):
        source = Path(project.settings["data_root"]) / "OAINonImaging"
    if source is not None and Path(source).is_dir():
        knees = _add_curated(knees, Path(source), echo)
        columns += [(name, description, f"{table}.{column if isinstance(column, str) else ', '.join(column)}")
                    for name, (table, column, _, description) in CURATED.items() if description]
    else:
        echo(f"No NDA tables in {source}: the table has no non-imaging columns" if source else
             "The project has no data_root: the table has no non-imaging columns (give --source)")

    step = _map_step(pipeline)
    if step is not None:
        # the latest maps, also when outdated: the status column says whether they are up to date
        done = [s.case_id for s in statuses if s.steps.get(step.name) in (DONE, STEP_OUTDATED)]
        echo(f"Measuring the cartilage subregions in the 2D maps of {len(done)} cases")
        resolution = step.stage.grid_resolution
        for structure in STRUCTURES:
            regions.masks(structure, resolution)  # once, before the threads need them

        def features(case_id):
            files = _map_files(project, step, case_id)
            if not all(f.is_file() for f in files.values()):
                return {}
            return regions.thickness_features({s: np.load(f) for s, f in files.items()}, resolution)

        with ThreadPoolExecutor() as pool:
            thickness = pd.DataFrame(list(pool.map(features, done)), index=pd.Index(done, name="case_id"))
        knees = knees.merge(thickness, left_on="case_id", right_index=True, how="left")
        for name in thickness.columns:
            _, region, statistic = name.split("_")
            columns.append((name, STATISTICS[statistic].format(_region_name(region)), "2D thickness maps"))

    path = project.path / "knees.parquet"
    knees.to_parquet(path, index=False)
    pd.DataFrame(columns, columns=["column", "description", "source"]).to_csv(
        project.path / "knees_columns.csv", index=False)
    echo(f"Wrote {path}: {len(knees)} rows, {knees.shape[1]} columns (described in knees_columns.csv)")
    return path


def read_maps(project, case_ids, pipeline=None) -> dict[str, np.ndarray]:
    """
    The 2D thickness maps of the cases, stacked in their order: {structure: float32 array shaped (cases, rows,
    columns)}, all NaN for a case without its map. pipeline replaces the project's, as in Project.run.
    """
    step = _map_step(pipeline or project.pipeline())
    shape = regions.masks("FC", step.stage.grid_resolution)["FC"].shape
    maps = {s: np.full((len(case_ids), *shape), np.nan, np.float32) for s in STRUCTURES}
    for i, case_id in enumerate(case_ids):
        for structure, file in _map_files(project, step, case_id).items():
            if file.is_file():
                maps[structure][i] = np.load(file)
    return maps


def _map_step(pipeline):
    return next((s for s in pipeline.steps() if s.name == "biomarkers/thickness_map_2d"), None)


def _map_files(project, step, case_id):
    return {s: project.case_folder(case_id) / step.folder / f"{s}_thickness.npy" for s in STRUCTURES}


def read_nda(path, columns=None) -> pd.DataFrame:
    """
    An NDA table (e.g. OAINonImaging/womac01.txt), or those of the given columns it has, with one row per
    patient_id and visit, and side ("right" or "left") for a knee's table. Where the NDA has several rows for one
    (repeated readings, or a form in parts), each column has its first value, from the reading project (readprj) with
    the most rows first. Columns of numbers are numbers.
    """
    names = pd.read_csv(path, sep="\t", nrows=0).columns
    keys = [c for c in ("src_subject_id", "visit", "side") if c in names]
    wanted = None if columns is None else [c for c in dict.fromkeys([*keys, *columns, "readprj"]) if c in names]
    table = pd.read_csv(path, sep="\t", skiprows=[1], dtype=str, usecols=wanted, low_memory=False)
    if "readprj" in table:
        rows = table.readprj.map(table.readprj.value_counts()).fillna(0)
        table = table.iloc[np.argsort(-rows.to_numpy(), kind="stable")]
    table = table.groupby(keys, sort=False).first().reset_index()
    for column in table.columns.drop(keys):
        try:
            table[column] = pd.to_numeric(table[column])
        except (ValueError, TypeError):
            pass
    if "side" in table:
        table["side"] = table.side.replace({"1": "right", "2": "left"})
    return table.rename(columns={"src_subject_id": "patient_id"})


def _add_curated(knees, source, echo):
    needed = {}
    for table, column, _, _ in CURATED.values():
        needed.setdefault(table, []).extend([column] if isinstance(column, str) else column)
    for table, wanted in needed.items():
        names = [name for name, (from_table, *_) in CURATED.items() if from_table == table]
        if not (source / f"{table}.txt").is_file():
            echo(f"No {table}.txt in {source}: {', '.join(names)} left empty")
            knees[names] = np.nan
            continue
        nda = read_nda(source / f"{table}.txt", wanted)
        for name in names:
            _, column, visit, _ = CURATED[name]
            rows = nda if visit in ("visit", None) else nda[nda.visit == visit]
            keys = ["patient_id", *(["visit"] if visit == "visit" else []), *(["side"] if "side" in nda else [])]
            if isinstance(column, str):
                values = rows.reindex(columns=keys + [column]).rename(columns={column: name})
            else:  # the right and left knees' columns
                values = rows.reindex(columns=keys + list(column)).melt(keys, list(column), "side", name)
                values["side"] = values.side.map(dict(zip(column, ("right", "left"))))
                keys.append("side")
            knees = knees.merge(values.drop_duplicates(keys), on=keys, how="left")
    knees["age"] = knees.age / 12
    for name, codes in CODES.items():
        knees[name] = knees[name].map(codes)
    since_enrollment = (knees.exam_date - pd.to_datetime(knees.pop("enrolled"), format="%m/%d/%Y")).dt.days
    knees["tkr_years"] = (knees.tkr_years - since_enrollment) / 365.25
    return knees[[c for c in knees.columns if c not in CURATED] + [name for name in CURATED if name in knees]]


def _exam_date(path):
    """The date of an OAI image, from its folder: .../PATIENT/YYYYMMDD/SERIES."""
    found = re.search(r"[/\\](\d{8})[/\\][^/\\]+[/\\]?$", str(path))
    return pd.to_datetime(found[1], format="%Y%m%d", errors="coerce") if found else pd.NaT


def _region_name(region):
    if region in REGION_NAMES:
        return REGION_NAMES[region]
    return f"{PARTS[region[0]]} {REGION_NAMES[region[1:]]}"

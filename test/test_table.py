from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pandas as pd

from oai_analysis import cli, regions, table
from oai_analysis.stages import BiomarkerExtractor
from test.test_project import make_pipeline, project  # noqa: F401 (a fixture)


@dataclass
class FakeMaps(BiomarkerExtractor):
    """2D maps 2 mm thick everywhere: the thickness_map_2d extractor without the atlas it needs."""
    name: ClassVar[str] = "thickness_map_2d"
    requires: ClassVar[tuple[str, ...]] = ("atlas_map",)
    grid_resolution: int = 300

    def run(self, case):
        return {f"{s}_thickness.npy": np.where(regions.masks(s)[s], 2.0, np.nan) for s in ("FC", "TC")}


def write_nda(path, rows):
    """An NDA table: the column names, their descriptions, then the rows."""
    lines = [rows[0], [f"about {name}" for name in rows[0]], *rows[1:]]
    path.write_text("\n".join("\t".join(f'"{value}"' for value in line) for line in lines) + "\n", encoding="utf-8")


def test_table(project, tmp_path):  # noqa: F811
    pipeline = make_pipeline(extractor=FakeMaps())
    project.run(pipeline=pipeline)
    source = tmp_path / "OAINonImaging"
    source.mkdir()
    write_nda(source / "enrollee01.txt", [
        ["src_subject_id", "visit", "gender", "interview_age", "interview_date", "e_cohort", "site"],
        ["1", "V00", "F", "870", "05/31/2005", "2", "C"], ["1", "V01", "F", "882", "06/15/2006", "", ""],
        ["2", "V00", "M", "600", "06/01/2005", "1", "A"], ["3", "V00", "M", "700", "06/01/2005", "3", "B"]])
    write_nda(source / "womac01.txt", [["src_subject_id", "visit", "womkpr", "womkpl"],
                                       ["1", "V00", "0", "7"], ["2", "V00", "3", ""], ["2", "V01", "5", "1"]])
    write_nda(source / "kxrsq01.txt", [  # two reading projects: the one with more readings wins
        ["src_subject_id", "visit", "side", "readprj", "xrkl"],
        ["1", "V00", "2", "37", "1"], ["1", "V00", "2", "15", "3"], ["1", "V00", "1", "15", "0"],
        ["2", "V00", "1", "15", "2"]])
    messages = []
    path = table.write(project, source, pipeline, echo=messages.append)

    knees = pd.read_parquet(path).set_index("case_id")
    assert list(knees.index) == ["1_00M_LEFT", "2_00M_RIGHT"]
    assert knees.status.tolist() == ["Succeeded", "Succeeded"] and knees.visit.tolist() == ["V00", "V00"]
    assert knees.sex.tolist() == ["F", "M"] and knees.age.tolist() == [72.5, 50.0]
    assert knees.cohort.tolist() == ["incidence", "progression"] and knees.site.tolist() == ["C", "A"]
    assert knees.womac_pain.tolist() == [7, 3]  # the left knee of patient 1, the right knee of patient 2
    assert knees.kl.tolist() == [3, 2] and knees.kl_baseline.tolist() == [3, 2]
    assert knees.bmi.isna().all()  # no oscf01.txt
    assert any(m.startswith("No oscf01.txt") for m in messages)
    assert (knees.thickness_cMT_mean == 2).all() and (knees.thickness_TC_denuded == 0).all()
    assert knees.query("sex == 'F' and 70 <= age < 80").index.tolist() == ["1_00M_LEFT"]

    columns = pd.read_csv(project.path / "knees_columns.csv")
    assert columns.column.tolist() == knees.reset_index().columns.tolist()
    assert columns.set_index("column").description["thickness_eMT_miv"] == (
        "Mean thickness of the thinnest 1% of the external medial tibia (Miv, mm)")

    maps = table.read_maps(project, ["2_00M_RIGHT", "1_00M_LEFT"], pipeline)
    assert maps["TC"].shape == (2, 310, 310) and np.nanmax(maps["TC"]) == 2

    assert cli.main(["table", str(project.path), "--source", str(tmp_path / "none")]) is None  # no NDA tables
    assert "sex" not in pd.read_parquet(path)


def test_exam_date():
    assert table._exam_date("OAIBaselineImages/results/0.E.1/9000099/20050712/10424405") == pd.Timestamp(2005, 7, 12)
    assert table._exam_date("a.nrrd") is pd.NaT

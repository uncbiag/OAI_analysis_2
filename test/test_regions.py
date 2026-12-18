import numpy as np

from oai_analysis import regions


def test_subregions_split_each_map():
    for structure, subregions in (("FC", regions.FEMUR), ("TC", regions.TIBIA)):
        masks = regions.masks(structure)
        assert (sum(masks[name].astype(int) for name in subregions) == masks[structure]).all()


def test_subregions_follow_the_anatomy():
    tibia = regions.masks("TC")
    assert tibia["MT"].sum() > tibia["LT"].sum()  # the medial plate is the larger one
    for plate in ("MT", "LT"):
        assert abs(tibia["c" + plate].sum() / tibia[plate].sum() - regions.CENTRAL_SHARE) < 0.01


def test_thickness_features():
    masks = {s: regions.masks(s) for s in ("FC", "TC")}
    maps = {s: np.where(masks[s][s], 2.0, np.nan) for s in masks}
    maps["TC"][masks["TC"]["cMT"]] = 0
    features = regions.thickness_features(maps)
    assert len(features) == 4 * (len(regions.REGIONS["FC"]) + len(regions.REGIONS["TC"])) + 2
    assert features["thickness_cMT_mean"] == 0 and features["thickness_cMT_denuded"] == 100
    assert features["thickness_aMT_mean"] == 2 and features["thickness_aMT_denuded"] == 0
    assert 0 < features["thickness_MT_mean"] < 2
    assert features["thickness_MT_miv"] == 0 and features["thickness_MT_mav"] == 2
    assert features["thickness_TrF_mean"] == 2
    assert features["thickness_MFTC_mean"] == features["thickness_MT_mean"] + 2

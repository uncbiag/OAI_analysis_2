"""
Cartilage thickness by subregion: a hundred numbers per knee for statistics, in place of the 2D maps' pixels.

The regions, their names and the measures follow Eckstein F, Wirth W. Quantitative Cartilage Imaging in Knee
Osteoarthritis. Arthritis 2011:475684 (https://doi.org/10.1155/2011/475684), approximated on the atlas
(doc_imgs/thickness_regions.png shows them):
- Tibia (TC): the medial and lateral plates (MT, LT), each split into a central subregion (cMT, cLT) and anterior,
  posterior, external (away from the knee's center) and internal ones around it (aMT, pMT, eMT, iMT; aLT, ...).
  The review leaves their shapes to its references; here the central one is an ellipse covering 20% of the plate,
  and the others are wedges meeting at its center along the diagonals of the plate's extent.
- Femur (FC): the weight-bearing condyles (cMF, cLF) run from the trochlear notch to 60% of the distance from it to
  the condyle's posterior end, with the posterior condyles (pMF, pLF) behind them and the trochlea (TrF) in front.
  The atlas surface has no trochlear notch, so the anterior edge of the tibial plate below stands in for it. The
  weight-bearing condyles are split into external, central and internal subregions (ecMF, ccMF, icMF; ecLF, ...),
  here equal thirds of their width.
- The medial and lateral femorotibial compartments (MFTC = MT + cMF, LFTC = LT + cLF), for the mean thickness.
The medial and lateral sides are split at the widest gap between them: between the tibial plates, and between the
posterior condyles.

The rules are applied to 3D positions: each pixel of a 2D map takes the position of the atlas vertex nearest to it
in the atlas' 2D embedding. The atlas is a left knee (right knees are mirrored to it) in LPS coordinates, so the
medial side has the smaller x, and the anterior side the smaller y.
"""
import functools

import numpy as np
from scipy.spatial import cKDTree
from vtk.util.numpy_support import vtk_to_numpy

from oai_analysis.algorithms.cartilage_shape_processing import grid_points, thickness_grid
from oai_analysis.atlas import Atlas

TIBIA = ("cMT", "aMT", "pMT", "eMT", "iMT", "cLT", "aLT", "pLT", "eLT", "iLT")
FEMUR = ("TrF", "ecMF", "ccMF", "icMF", "pMF", "ecLF", "ccLF", "icLF", "pLF")
# each region, as the subregions it is made of
REGIONS = {
    "FC": {"FC": FEMUR, "TrF": ("TrF",), "cMF": FEMUR[1:4], "pMF": ("pMF",), "cLF": FEMUR[5:8], "pLF": ("pLF",),
           **{name: (name,) for name in FEMUR[1:4] + FEMUR[5:8]}},
    "TC": {"TC": TIBIA, "MT": TIBIA[:5], "LT": TIBIA[5:], **{name: (name,) for name in TIBIA}},
}
COMPARTMENTS = {"MFTC": ("MT", "cMF"), "LFTC": ("LT", "cLF")}  # their mean thickness is the sum of their plates'
CENTRAL_SHARE = 0.2  # of a tibial plate's area, in its central ellipse
WEIGHT_BEARING_SHARE = 0.6  # of the distance from a condyle's anterior edge to its posterior end
DENUDED_MM = 0.1  # thinner than this counts as no cartilage
EXTREME_SHARE = 0.01  # of a region's area, whose thickness is averaged into miv and mav


@functools.cache
def masks(structure, grid_resolution=300) -> dict[str, np.ndarray]:
    """The regions of a structure's 2D map (see REGIONS): each one's pixels, as a boolean array shaped like the map."""
    atlas = Atlas.default()
    embedded = atlas.embedding_2d[structure]
    inside = ~np.isnan(thickness_grid(embedded, np.ones(len(embedded)), ninter=grid_resolution)[0])
    x, y = grid_points(embedded, grid_resolution)
    _, nearest = cKDTree(embedded).query(np.c_[x[inside], y[inside]])
    position = _positions(atlas, structure)[nearest]
    names = _femur(position, _positions(atlas, "TC")) if structure == "FC" else _tibia(position)
    result = {}
    for region, parts in REGIONS[structure].items():
        result[region] = np.zeros(inside.shape, bool)
        result[region][inside] = np.isin(names, parts)
    return result


def thickness_features(maps, grid_resolution=300) -> dict[str, float]:
    """
    The thickness features of a case's 2D maps ({structure: map}, see the thickness_map_2d biomarker), as the review
    names them, for each region (e.g. thickness_cMT_mean):
    - mean: the mean thickness in mm, denuded areas counting as 0 (ThCtAB.Me);
    - miv, mav: the mean thickness of its thinnest and thickest EXTREME_SHARE (Miv, Mav);
    - denuded: the percentage of its area with less than DENUDED_MM of cartilage (dAB%).
    With both maps, also the mean thickness of the femorotibial compartments (e.g. thickness_MFTC_mean).
    """
    features = {}
    for structure, grid in maps.items():
        for region, mask in masks(structure, grid_resolution).items():
            if mask.shape != grid.shape:
                raise ValueError(f"The {structure} map is {grid.shape}, not {mask.shape}: was it made with "
                                 f"grid_resolution {grid_resolution}?")
            values = np.sort(grid[mask][~np.isnan(grid[mask])])
            extreme = max(1, round(EXTREME_SHARE * len(values)))
            features |= {f"thickness_{region}_mean": values.mean(), f"thickness_{region}_miv": values[:extreme].mean(),
                         f"thickness_{region}_mav": values[-extreme:].mean(),
                         f"thickness_{region}_denuded": 100 * (values < DENUDED_MM).mean()}
    for compartment, plates in COMPARTMENTS.items():
        if all(f"thickness_{plate}_mean" in features for plate in plates):
            features[f"thickness_{compartment}_mean"] = sum(features[f"thickness_{plate}_mean"] for plate in plates)
    return {name: float(value) for name, value in features.items()}


def _positions(atlas, structure):
    """The 3D positions of the vertices that the atlas' 2D embedding has."""
    return vtk_to_numpy(atlas.inner_mesh[structure].GetPoints().GetData())[:len(atlas.embedding_2d[structure])]


def _gap(values):
    """The middle of the widest gap between the values."""
    values = np.sort(values)
    i = np.argmax(np.diff(values))
    return (values[i] + values[i + 1]) / 2


def _tibia(position):
    x, y = position[:, 0], position[:, 1]
    medial = x < _gap(x)
    names = np.empty(len(position), object)
    for plate, side, outward in (("MT", medial, -1), ("LT", ~medial, 1)):
        # coordinates in which the plate's extent is the unit square, centered on the plate
        dx = (x[side] - x[side].mean()) / np.ptp(x[side]) * outward  # > 0: away from the knee's center
        dy = (y[side] - y[side].mean()) / np.ptp(y[side])  # > 0: posterior
        wedge = np.where(np.abs(dy) >= np.abs(dx), np.where(dy < 0, "a", "p"), np.where(dx > 0, "e", "i"))
        distance = np.hypot(dx, dy)
        wedge[distance <= np.quantile(distance, CENTRAL_SHARE)] = "c"
        names[side] = np.char.add(wedge, plate)
    return names


def _femur(position, tibia):
    x, y = position[:, 0], position[:, 1]
    medial = x < _gap(x[y > np.median(y)])  # the gap between the posterior condyles
    medial_tibia = tibia[:, 0] < _gap(tibia[:, 0])
    names = np.full(len(position), "TrF", object)
    for condyle, side, below, outward in (("MF", medial, medial_tibia, -1), ("LF", ~medial, ~medial_tibia, 1)):
        front, back = tibia[below, 1].min(), y[side].max()
        behind = side & (y > front)
        weight_bearing = behind & (y <= front + WEIGHT_BEARING_SHARE * (back - front))
        names[behind & ~weight_bearing] = "p" + condyle
        across = x[weight_bearing] * outward  # grows away from the knee's center
        third = np.minimum((across - across.min()) / np.ptp(across) * 3, 2).astype(int)
        names[weight_bearing] = np.char.add(np.array(["i", "c", "e"])[third], "c" + condyle)
    return names

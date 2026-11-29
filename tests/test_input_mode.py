"""Studies whose inputs differ between the samples: the tree they are drawn on."""

import numpy as np
import pytest
import xarray as xr
from test_app import tiny_study

from lungscope.views import entity_mesh

ELASTICITY = [[0.0, 0.0, 0.0, 5000.0, 7000.0], [0.0, 0.0, 0.0, 6000.0, 6500.0]]  # on the two terminal units


def sampled_study() -> xr.Dataset:
    """tiny_study whose terminal units' elasticity differs between its 2 samples, as load_study gives it."""
    study = tiny_study()
    study["elasticity_e"] = (("realization", "entity"), ELASTICITY)
    study["elasticity_e"].attrs["units"] = "Pa"
    return study


def shaped_study() -> xr.Dataset:
    """sampled_study whose airway radius differs between the samples too: 0.9 and 1.1 times tiny_study's."""
    study = sampled_study()
    radius = study["radius"].values
    study = study.drop_vars("radius")
    study["radius"] = (("realization", "entity"), [0.9 * radius, 1.1 * radius])
    study["radius"].attrs["units"] = "mm"
    return study


def test_a_tree_whose_shape_differs_between_samples_is_drawn_by_its_mean():
    study = shaped_study()
    mesh = entity_mesh(study)
    np.testing.assert_allclose(mesh.cell_data["radius"], [2.0, 1.5, 1.4, 0.0, 0.0])
    v0 = study["v0"].values
    study = study.drop_vars("v0")
    study["v0"] = (("realization", "entity"), [0.5 * v0, 1.5 * v0])
    np.testing.assert_allclose(entity_mesh(study).cell_data["v0"], v0)  # the terminal units stay what they are
    blocks = study["block_id"].values
    study = study.drop_vars("block_id")
    study["block_id"] = (("realization", "entity"), [blocks, blocks[::-1]])
    with pytest.raises(ValueError, match="block_id differs between samples"):
        entity_mesh(study)

"""Tests for the total mass of a biomechanical model, exposed as ``model.mass``."""

import numpy as np
import pytest

from bionc import TransformationMatrixType
from .utils import TestUtils


def _import_bionc(bionc_type):
    if bionc_type == "casadi":
        from bionc.bionc_casadi import BiomechanicalModel, NaturalSegment
    else:
        from bionc.bionc_numpy import BiomechanicalModel, NaturalSegment
    return BiomechanicalModel, NaturalSegment


def _make_segment(NaturalSegment, name, mass=None):
    """Build a segment with complete inertial parameters when a mass is given, a geometry-only one otherwise."""
    if mass is None:
        return NaturalSegment(name=name, length=1.0)
    return NaturalSegment.with_cartesian_inertial_parameters(
        name=name,
        alpha=np.pi / 2,
        beta=np.pi / 2,
        gamma=np.pi / 2,
        length=1.0,
        mass=mass,
        center_of_mass=np.array([0.0, 0.0, 0.0]),
        inertia=np.eye(3),
        inertial_transformation_matrix=TransformationMatrixType.Buv,
    )


@pytest.mark.parametrize(
    "bionc_type",
    [
        "numpy",
        "casadi",
    ],
)
def test_model_mass_sums_segment_masses_and_skips_ground(bionc_type):
    BiomechanicalModel, NaturalSegment = _import_bionc(bionc_type)
    model = BiomechanicalModel()
    # The ground is not a moving body: even with a mass set, it must not contribute to the total mass
    model["pelvis"] = _make_segment(NaturalSegment, "pelvis", mass=100.0)
    model["thigh"] = _make_segment(NaturalSegment, "thigh", mass=7.5)
    model["shank"] = _make_segment(NaturalSegment, "shank", mass=3.25)
    model.remove_joint("free_joint_pelvis")
    model.set_ground_segment("pelvis")

    assert model.has_ground_segment
    assert "pelvis" not in model.segments_no_ground
    TestUtils.assert_equal(model.mass, 10.75)


@pytest.mark.parametrize(
    "bionc_type",
    [
        "numpy",
        "casadi",
    ],
)
def test_model_mass_is_undefined_until_every_segment_has_a_mass(bionc_type):
    BiomechanicalModel, NaturalSegment = _import_bionc(bionc_type)
    model = BiomechanicalModel()
    model["thigh"] = _make_segment(NaturalSegment, "thigh", mass=2.0)
    model["shank"] = _make_segment(NaturalSegment, "shank", mass=None)

    assert model["shank"].mass is None
    # A partial sum would be misleading, so the total mass is undefined as long as one segment is massless
    assert model.mass is None
    assert "Total mass: not defined" in str(model)

    # Assigning inertial parameters to the missing segment defines the total mass
    model["shank"].set_inertial_parameters(
        mass=3.0,
        center_of_mass=np.array([0.0, 0.0, 0.0]),
        inertia_matrix=np.eye(3),
        transformation_matrix=TransformationMatrixType.Buv,
    )
    TestUtils.assert_equal(model.mass, 5.0)
    assert "Total mass: 5.0000 kg" in str(model)

    # Replacing the inertial parameters is reflected immediately: the property is computed, not cached
    model["shank"].set_inertial_parameters(
        mass=4.0,
        center_of_mass=np.array([0.0, 0.0, 0.0]),
        inertia_matrix=np.eye(3),
        transformation_matrix=TransformationMatrixType.Buv,
    )
    TestUtils.assert_equal(model.mass, 6.0)


@pytest.mark.parametrize(
    "bionc_type",
    [
        "numpy",
        "casadi",
    ],
)
def test_model_mass_is_updated_when_a_segment_is_added(bionc_type):
    BiomechanicalModel, NaturalSegment = _import_bionc(bionc_type)
    model = BiomechanicalModel()
    model["thigh"] = _make_segment(NaturalSegment, "thigh", mass=7.5)
    TestUtils.assert_equal(model.mass, 7.5)

    model["shank"] = _make_segment(NaturalSegment, "shank", mass=3.25)
    TestUtils.assert_equal(model.mass, 10.75)


@pytest.mark.parametrize(
    "bionc_type",
    [
        "numpy",
        "casadi",
    ],
)
def test_empty_model_mass_is_zero(bionc_type):
    BiomechanicalModel, _ = _import_bionc(bionc_type)
    TestUtils.assert_equal(BiomechanicalModel().mass, 0.0)


def test_model_mass_is_preserved_when_converting_to_casadi():
    from bionc.bionc_numpy import BiomechanicalModel, NaturalSegment

    model = BiomechanicalModel()
    model["thigh"] = _make_segment(NaturalSegment, "thigh", mass=7.5)
    model["shank"] = _make_segment(NaturalSegment, "shank", mass=3.25)

    casadi_model = model.to_mx()
    TestUtils.assert_equal(casadi_model.mass, 10.75)


def test_model_mass_is_preserved_by_save_and_load(tmp_path):
    from bionc.bionc_numpy import BiomechanicalModel, NaturalSegment

    model = BiomechanicalModel()
    model["thigh"] = _make_segment(NaturalSegment, "thigh", mass=7.5)
    model["shank"] = _make_segment(NaturalSegment, "shank", mass=3.25)

    filename = tmp_path / "model_with_mass.nc"
    model.save(str(filename))
    loaded_model = BiomechanicalModel.load(str(filename))

    TestUtils.assert_equal(loaded_model.mass, 10.75)


def test_model_mass_undefined_is_preserved_by_save_and_load(tmp_path):
    from bionc.bionc_numpy import BiomechanicalModel, NaturalSegment

    model = BiomechanicalModel()
    model["thigh"] = _make_segment(NaturalSegment, "thigh", mass=7.5)
    model["shank"] = _make_segment(NaturalSegment, "shank", mass=None)

    filename = tmp_path / "model_without_mass.nc"
    model.save(str(filename))
    loaded_model = BiomechanicalModel.load(str(filename))

    assert loaded_model.mass is None


def test_model_mass_stays_a_casadi_expression_when_a_segment_mass_is_symbolic():
    from casadi import Function, MX
    from bionc.bionc_casadi import BiomechanicalModel, NaturalSegment

    mass = MX.sym("mass")
    model = BiomechanicalModel()
    model["segment"] = NaturalSegment(name="segment", length=1.0, mass=mass)

    assert isinstance(model.mass, MX)
    total_mass = Function("total_mass", [mass], [model.mass])
    assert total_mass(2.5).full().item() == 2.5

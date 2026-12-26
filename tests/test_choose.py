"""Which photo is drawn where: moving cars, burnt-out roofs, trees and brightness."""

import numpy as np

from photogrammetry.pipeline import ortho
from photogrammetry.pipeline.choose import Choice, _middle, fill_pits
from photogrammetry.pipeline.objects import Objects

SPACING = 0.05
SIZE = 240


def _judged(ground, colour, burnt=None):
    """Runs the comparison on one patch that every photo sees."""
    count = len(colour)
    everywhere = np.ones(ground.shape, bool)
    choice = Choice(ground, everywhere, SPACING, np.zeros(ground.shape, np.int32))
    nothing = np.zeros((count, *ground.shape), bool)
    burnt = np.zeros((count, *ground.shape), np.float32) if burnt is None else burnt
    here = slice(0, SIZE), slice(0, SIZE)
    return choice._judge(colour.astype(np.float32), burnt, ~nothing, nothing, nothing, here)


def _asphalt(count=7):
    noise = np.random.default_rng(1).normal(0, 2, (count, SIZE, SIZE, 1))
    return np.array([95.0, 90.0, 85.0]) + noise


def test_a_passing_car_is_held_against_its_photo_only():
    colour = _asphalt()
    colour[2, 80:120, 60:150] = 230
    *_, against = _judged(np.zeros((SIZE, SIZE), np.float32), colour)
    assert against[2][85:115, 65:145].min() >= 85
    assert against[2][:40, :].max() < 10
    assert max(a.max() for k, a in enumerate(against) if k != 2) < 10


def test_a_parked_car_stays():
    colour = _asphalt()
    colour[:, 80:120, 60:150] = 230
    *_, against = _judged(np.zeros((SIZE, SIZE), np.float32), colour)
    assert max(a.max() for a in against) < 10


def test_burnt_out_photos_give_way_to_one_that_is_not():
    colour = np.full((5, SIZE, SIZE, 3), 240.0)
    burnt = np.zeros((5, SIZE, SIZE), np.float32)
    burnt[0] = 1
    flat = np.zeros((SIZE, SIZE), np.float32)
    against = _judged(flat, colour, burnt)[-1]
    assert against[0].min() > 20 and against[1].max() < 10
    burnt[:] = 1  # nothing better to turn to
    assert max(a.max() for a in _judged(flat, colour, burnt)[-1]) < 10


def test_only_trees_get_a_smoother_surface():
    bumps = np.random.default_rng(2).normal(0, 0.6, (SIZE, SIZE)).astype(np.float32)
    bumps[:, :SIZE // 2] = 0
    colour = _asphalt()
    colour[:, :, SIZE // 2:] = [60, 110, 40]
    ground, tree, *_ = _judged(bumps, colour)
    woods, road = np.s_[20:-20, SIZE // 2 + 30:-20], np.s_[:, :SIZE // 2 - 30]
    assert tree[woods].min() > 0.9 and ground[woods].std() < 0.2 * bumps[woods].std()
    assert tree[road].max() == 0 and (ground[road] == bumps[road]).all()


def test_middle_leaves_out_what_is_missing():
    stack = np.array([[1, np.nan], [5, np.nan], [np.nan, np.nan], [9, np.nan]])
    assert _middle(stack).tolist() == [5, 0]


def test_bright_colours_are_eased_not_cut_off():
    out = ortho._ease(np.array([100.0, ortho.KNEE, 230.0, 300.0, 340.0]))
    assert out[0] == 100 and out[1] == ortho.KNEE
    assert (np.diff(out) > 1).all() and out[-1] < 255


def test_pits_in_a_roof_are_filled_but_not_the_gap_between_cars():
    roof = np.full((SIZE, SIZE), 4.0, np.float32)
    roof[100:106, 100:106] = 0
    assert (fill_pits(roof, SPACING) == 4).all()
    cars = np.zeros((SIZE, SIZE), np.float32)
    cars[60:150, 60:95] = cars[60:150, 105:140] = 1.5  # half a metre apart
    assert (fill_pits(cars, SPACING) == cars).all()


def test_only_plants_keep_their_surroundings():
    ground = np.zeros((400, 400), np.float32)
    ground[100:180, 100:140] = ground[250:290, 250:290] = 1.5
    leafy = np.zeros(ground.shape, bool)
    leafy[250:290, 250:290] = True
    things = Objects(ground, np.ones(ground.shape, bool), SPACING)
    assert things.count == 2 and things.alpha[95, 120] > 0.4 and things.alpha[245, 270] > 0.4
    things.trim(leafy)
    assert things.alpha[95, 120] == 0 and things.alpha[140, 120] > 0.99
    assert things.alpha[245, 270] > 0.4

import numpy as np
import pytest

from stage2.masking.geometry import (
    Square,
    best_wrist_background_square,
    compute_target_square,
    coverage,
    matched_background_square,
    minimum_centroid_square,
    minimum_overlap_square,
)


def _brute_force_min_overlap(target, fraction, penalty):
    h, w = target.shape
    for side in range(1, min(h, w) + 1):
        cands = []
        for y0 in range(h - side + 1):
            for x0 in range(w - side + 1):
                sq = Square(x0, y0, side)
                if coverage(target, sq) >= fraction:
                    pen = int(penalty[y0 : y0 + side, x0 : x0 + side].sum())
                    cands.append((pen, y0, x0, sq))
        if cands:
            cands.sort(key=lambda item: (item[0], item[1], item[2]))
            return cands[0][3]
    raise ValueError('No fit')


@pytest.mark.parametrize('fraction', [0.25, 0.5, 0.75, 1.0])
def test_minimum_overlap_square_matches_brute_force(fraction):
    rng = np.random.default_rng(7)
    target = np.zeros((32, 40), dtype=bool)
    target[10:18, 12:22] = True
    penalty = np.zeros_like(target)
    penalty[8:20, 18:28] = True
    penalty |= rng.random((32, 40)) < 0.05
    penalty &= ~target

    fast = minimum_overlap_square(target, fraction, priority_penalties=(penalty,))
    bf = _brute_force_min_overlap(target, fraction, penalty)
    assert fast.side == bf.side
    assert coverage(target, fast) >= fraction
    f_pen = int(penalty[fast.y0 : fast.y0 + fast.side, fast.x0 : fast.x0 + fast.side].sum())
    b_pen = int(penalty[bf.y0 : bf.y0 + bf.side, bf.x0 : bf.x0 + bf.side].sum())
    assert f_pen == b_pen


def test_min_overlap_reduces_unintended_overlap_vs_centroid():
    target = np.zeros((60, 60), dtype=bool)
    # Dense left lobe (60 px) + thin right arm (16 px): centroid pulls right,
    # while a 50% (38 px) square fits cleanly on the left lobe without hitting neighbor.
    target[20:30, 20:26] = True
    target[24:26, 26:34] = True
    neighbor = np.zeros((60, 60), dtype=bool)
    neighbor[20:24, 26:34] = True
    neighbor[26:30, 26:34] = True

    cent = minimum_centroid_square(target, 0.5)
    min_ov = compute_target_square(
        target, 0.5, placement='min_overlap_square', priority_penalties=(neighbor,)
    )
    cent_overlap = int(neighbor[cent.y0 : cent.y0 + cent.side, cent.x0 : cent.x0 + cent.side].sum())
    min_overlap = int(neighbor[min_ov.y0 : min_ov.y0 + min_ov.side, min_ov.x0 : min_ov.x0 + min_ov.side].sum())
    assert cent_overlap > 0
    assert min_overlap == 0
    assert min_ov.side <= cent.side


def test_matched_background_strict_tabletop_and_wrist_bg():
    tabletop = np.zeros((40, 40), dtype=bool)
    tabletop[5:35, 5:35] = True
    forbidden = ~tabletop
    sq = matched_background_square(10, (15, 15), forbidden_mask=forbidden, allowed_mask=tabletop, width=40, height=40)
    assert sq.side == 10
    with pytest.raises(ValueError):
        matched_background_square(12, (6, 6), forbidden_mask=forbidden, allowed_mask=tabletop, width=40, height=40)

    w_sq, clean = best_wrist_background_square(8, forbidden_mask=forbidden, preferred_mask=tabletop, width=40, height=40)
    assert clean is True
    assert tabletop[w_sq.y0 : w_sq.y0 + w_sq.side, w_sq.x0 : w_sq.x0 + w_sq.side].all()

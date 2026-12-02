import numpy as np
import pytest

from stage2.masking.geometry import (
    Square,
    best_wrist_background_square,
    cap_square_side,
    compute_target_square,
    coverage,
    expand_and_shift_square,
    matched_background_square,
    matched_background_square_flexible,
    matched_background_square_min_leakage,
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


def test_expand_and_shift_preserves_full_coverage_and_flexible_bg():
    target = np.zeros((100, 100), dtype=bool)
    target[40:60, 40:60] = True
    base = minimum_overlap_square(target, 1.0)
    shifted = expand_and_shift_square(
        base, side_scale=1.5, offcenter_frac=(0.18, -0.15), must_cover_mask=target, width=100, height=100
    )
    assert shifted.side == 30
    assert coverage(target, shifted) == 1.0
    assert (shifted.x0 + shifted.side / 2.0) > 50.0

    forbidden = np.zeros((100, 100), dtype=bool)
    forbidden[40:60, 40:60] = True
    bg, did_shift = matched_background_square_flexible(
        30, (50, 50), forbidden_mask=forbidden, allowed_mask=~forbidden, allow_shift=True, width=100, height=100
    )
    assert did_shift is True
    assert not forbidden[bg.y0 : bg.y0 + bg.side, bg.x0 : bg.x0 + bg.side].any()


def test_wrist_bg_prefer_periphery_and_cap_square_side():
    tabletop = np.ones((100, 100), dtype=bool)
    forbidden = np.zeros((100, 100), dtype=bool)
    p_sq, clean_p = best_wrist_background_square(
        20, forbidden_mask=forbidden, preferred_mask=tabletop, width=100, height=100, prefer_position='periphery'
    )
    c_sq, clean_c = best_wrist_background_square(
        20, forbidden_mask=forbidden, preferred_mask=tabletop, width=100, height=100, prefer_position='center'
    )
    assert clean_p and clean_c
    dist_p = (p_sq.x0 + 10 - 50.0) ** 2 + (p_sq.y0 + 10 - 50.0) ** 2
    dist_c = (c_sq.x0 + 10 - 50.0) ** 2 + (c_sq.y0 + 10 - 50.0) ** 2
    assert dist_p > dist_c

    target = np.zeros((200, 200), dtype=bool)
    target[20:40, 140:160] = True
    capped = cap_square_side(Square(0, 0, 200), 60, target_mask=target, width=200, height=200)
    assert capped.side == 60
    assert coverage(target, capped) == 1.0


def test_matched_background_square_min_leakage():
    hard = np.zeros((80, 80), dtype=bool)
    hard[0:40, 0:80] = True
    soft = np.zeros((80, 80), dtype=bool)
    # Only the right bottom 20x20 is completely clean
    soft[40:80, 0:60] = True
    sq0, shifted0, leak0 = matched_background_square_min_leakage(
        20, (70, 70), hard_forbidden=hard, soft_forbidden=soft, width=80, height=80
    )
    assert leak0 == 0
    assert shifted0 is False
    assert not hard[sq0.y0 : sq0.y0 + sq0.side, sq0.x0 : sq0.x0 + sq0.side].any()

    # Now require a 25x25 window; no 0-leakage exists, must avoid hard and minimize soft pixels
    soft_small = np.zeros((80, 80), dtype=bool)
    soft_small[40:80, 0:56] = True  # leaves 24 cols clean -> minimal leak for 25x25 is 25 pixels (1 col * 25 rows)
    sq1, shifted1, leak1 = matched_background_square_min_leakage(
        25, (65, 65), hard_forbidden=hard, soft_forbidden=soft_small, width=80, height=80
    )
    assert shifted1 is True
    assert leak1 == 25
    assert not hard[sq1.y0 : sq1.y0 + sq1.side, sq1.x0 : sq1.x0 + sq1.side].any()

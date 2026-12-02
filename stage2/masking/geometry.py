"""Stage 2 mask geometry: integral-image overlap-minimizing placement and full diagnostics."""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Square:
    x0: int
    y0: int
    side: int

    @property
    def bbox(self):
        return self.x0, self.y0, self.x0 + self.side, self.y0 + self.side

    @property
    def area(self):
        return self.side ** 2

    def validate(self, width, height):
        if (
            self.side < 0
            or self.x0 < 0
            or self.y0 < 0
            or self.x0 + self.side > width
            or self.y0 + self.side > height
        ):
            raise ValueError('Mask square is outside image bounds')

    def to_dict(self):
        return {'bbox': list(self.bbox), 'side': self.side, 'pixel_area': self.area}


def square_at(center, side, width, height):
    if not isinstance(side, int) or side < 0:
        raise ValueError('side must be a nonnegative integer')
    square = Square(
        math.floor(center[0] - side / 2 + 0.5),
        math.floor(center[1] - side / 2 + 0.5),
        side,
    )
    square.validate(width, height)
    return square


def coverage(target, square):
    target = np.asarray(target, dtype=bool)
    if not target.any():
        raise ValueError('No visible target pixels')
    square.validate(target.shape[1], target.shape[0])
    x0, y0, x1, y1 = square.bbox
    return float(target[y0:y1, x0:x1].sum() / target.sum())


def mask_rgb(rgb, square):
    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError('Expected HWC uint8 RGB')
    square.validate(rgb.shape[1], rgb.shape[0])
    result = rgb.copy()
    x0, y0, x1, y1 = square.bbox
    result[y0:y1, x0:x1] = 128
    return result


def minimum_centroid_square(target, fraction):
    """Stage 1 baseline: smallest centroid-centered square achieving target coverage >= fraction."""
    target = np.asarray(target, dtype=bool)
    if target.ndim != 2 or not target.any() or not 0 < fraction <= 1:
        raise ValueError('Need a nonempty 2D target and 0 < fraction <= 1')
    ys, xs = np.nonzero(target)
    center = (float(xs.mean() + 0.5), float(ys.mean() + 0.5))
    h, w = target.shape
    for side in range(1, min(h, w) + 1):
        try:
            square = square_at(center, side, w, h)
        except ValueError:
            continue
        if coverage(target, square) >= fraction:
            return square
    raise ValueError('Requested centroid-centered target coverage cannot fit inside image')


def _integral_image(mask_bool):
    mask_int = np.asarray(mask_bool, dtype=np.int64)
    h, w = mask_int.shape
    ii = np.zeros((h + 1, w + 1), dtype=np.int64)
    ii[1:, 1:] = np.cumsum(np.cumsum(mask_int, axis=0), axis=1)
    return ii


def _window_sums(ii, side, y0_min, y0_max, x0_min, x0_max):
    ys = np.arange(y0_min, y0_max + 1)[:, None]
    xs = np.arange(x0_min, x0_max + 1)[None, :]
    return ii[ys + side, xs + side] - ii[ys, xs + side] - ii[ys + side, xs] + ii[ys, xs]


def minimum_overlap_square(target, fraction, priority_penalties=(), side_slack=0):
    """Smallest in-bounds square covering >= fraction of target while minimizing penalty overlaps.

    For fraction == 1.0, places the tightest square containing the entire target bbox.
    For 0 < fraction < 1.0, finds the minimum side s_min via binary search on 2D integral images,
    then picks the candidate across [s_min, s_min + side_slack] minimizing priority_penalties
    lexicographically, then side, then squared distance to the target centroid, then (y0, x0).
    """
    target = np.asarray(target, dtype=bool)
    if target.ndim != 2 or not target.any() or not 0 < fraction <= 1:
        raise ValueError('Need a nonempty 2D target and 0 < fraction <= 1')
    if side_slack < 0:
        raise ValueError('side_slack must be nonnegative')

    h, w = target.shape
    ys, xs = np.nonzero(target)
    ty0, ty1 = int(ys.min()), int(ys.max()) + 1
    tx0, tx1 = int(xs.min()), int(xs.max()) + 1
    cx, cy = float(xs.mean() + 0.5), float(ys.mean() + 0.5)
    target_area = int(ys.size)
    target_ii = _integral_image(target)

    def candidate_bounds(side):
        y0_min = max(0, ty0 - side + 1)
        y0_max = min(h - side, ty1 - 1)
        x0_min = max(0, tx0 - side + 1)
        x0_max = min(w - side, tx1 - 1)
        return y0_min, y0_max, x0_min, x0_max

    def has_valid(side):
        y0_min, y0_max, x0_min, x0_max = candidate_bounds(side)
        if y0_min > y0_max or x0_min > x0_max:
            return False
        counts = _window_sums(target_ii, side, y0_min, y0_max, x0_min, x0_max)
        return bool(np.any((counts.astype(np.float64) / float(target_area)) >= fraction))

    max_side = min(h, w)
    if fraction == 1.0:
        s_min = max(ty1 - ty0, tx1 - tx0)
        if s_min > max_side or not has_valid(s_min):
            raise ValueError('100% target bounding square cannot fit inside image')
    else:
        lo = max(1, math.isqrt(math.ceil(fraction * target_area)))
        if lo > max_side:
            raise ValueError('Target coverage cannot fit inside image')
        hi = max_side
        if not has_valid(hi):
            raise ValueError('Target coverage cannot fit inside image')
        while lo < hi:
            mid = (lo + hi) // 2
            if has_valid(mid):
                hi = mid
            else:
                lo = mid + 1
        s_min = lo

    penalty_iis = [_integral_image(np.asarray(p, dtype=bool)) for p in priority_penalties]
    best_key = None
    best_square = None

    for side in range(s_min, min(s_min + side_slack, max_side) + 1):
        y0_min, y0_max, x0_min, x0_max = candidate_bounds(side)
        if y0_min > y0_max or x0_min > x0_max:
            continue
        counts = _window_sums(target_ii, side, y0_min, y0_max, x0_min, x0_max)
        valid_mask = (counts.astype(np.float64) / float(target_area)) >= fraction
        if not np.any(valid_mask):
            continue
        rel_ys, rel_xs = np.nonzero(valid_mask)
        cand_y0 = rel_ys + y0_min
        cand_x0 = rel_xs + x0_min

        pen_arrays = [
            _window_sums(pii, side, y0_min, y0_max, x0_min, x0_max)[rel_ys, rel_xs]
            for pii in penalty_iis
        ]
        dist2 = (cand_x0 + side / 2.0 - cx) ** 2 + (cand_y0 + side / 2.0 - cy) ** 2
        # Lexicographic sort via np.lexsort (last key is primary).
        sort_keys = [cand_x0, cand_y0, dist2] + list(reversed(pen_arrays))
        idx = int(np.lexsort(sort_keys)[0])
        key = tuple(int(p[idx]) for p in pen_arrays) + (
            side,
            float(dist2[idx]),
            int(cand_y0[idx]),
            int(cand_x0[idx]),
        )
        if best_key is None or key < best_key:
            best_key = key
            best_square = Square(int(cand_x0[idx]), int(cand_y0[idx]), int(side))

    if best_square is None:
        raise ValueError('No valid target square found')
    return best_square


def compute_target_square(target, fraction, placement='min_overlap_square', priority_penalties=(), side_slack=0):
    if placement == 'min_overlap_square':
        return minimum_overlap_square(
            target, fraction, priority_penalties=priority_penalties, side_slack=side_slack
        )
    if placement == 'centroid_square':
        return minimum_centroid_square(target, fraction)
    raise ValueError(f'Unknown mask placement: {placement}')


def matched_background_square(side, anchor, forbidden_mask, allowed_mask=None, width=512, height=512):
    """Place an area-matched background square at anchor and verify zero forbidden/outside pixels."""
    square = square_at(anchor, int(side), width, height)
    x0, y0, x1, y1 = square.bbox
    if np.asarray(forbidden_mask, dtype=bool)[y0:y1, x0:x1].any():
        raise ValueError(f'Background square at {anchor} side={side} covers forbidden pixels')
    if allowed_mask is not None and not np.asarray(allowed_mask, dtype=bool)[y0:y1, x0:x1].all():
        raise ValueError(f'Background square at {anchor} side={side} falls outside allowed region')
    return square


def expand_and_shift_square(
    base_square,
    side_scale=1.0,
    offcenter_frac=(0.0, 0.0),
    must_cover_mask=None,
    width=512,
    height=512,
):
    """Scale and shift a square off-center while guaranteeing 100% coverage of must_cover_mask if given."""
    new_side = min(min(width, height), max(1, int(round(base_square.side * float(side_scale)))))
    cx = base_square.x0 + base_square.side / 2.0
    cy = base_square.y0 + base_square.side / 2.0
    scx = cx + float(offcenter_frac[0]) * new_side
    scy = cy + float(offcenter_frac[1]) * new_side
    x0 = math.floor(scx - new_side / 2.0 + 0.5)
    y0 = math.floor(scy - new_side / 2.0 + 0.5)
    x0 = max(0, min(width - new_side, x0))
    y0 = max(0, min(height - new_side, y0))

    if must_cover_mask is not None:
        m = np.asarray(must_cover_mask, dtype=bool)
        if m.any():
            ys, xs = np.nonzero(m)
            ty0, ty1 = int(ys.min()), int(ys.max()) + 1
            tx0, tx1 = int(xs.min()), int(xs.max()) + 1
            if new_side >= (tx1 - tx0) and new_side >= (ty1 - ty0):
                lo_x = max(0, tx1 - new_side)
                hi_x = min(width - new_side, tx0)
                lo_y = max(0, ty1 - new_side)
                hi_y = min(height - new_side, ty0)
                x0 = max(lo_x, min(hi_x, x0))
                y0 = max(lo_y, min(hi_y, y0))

    sq = Square(int(x0), int(y0), int(new_side))
    sq.validate(width, height)
    return sq


def matched_background_square_flexible(
    side,
    anchor,
    forbidden_mask,
    allowed_mask=None,
    allow_shift=False,
    width=512,
    height=512,
):
    """Place an area-matched background square at anchor, shifting cleanly if allow_shift=True."""
    try:
        return matched_background_square(
            side, anchor, forbidden_mask, allowed_mask=allowed_mask, width=width, height=height
        ), False
    except ValueError:
        if not allow_shift:
            raise

    side = int(side)
    if side <= 0:
        return Square(0, 0, 0), False
    if side > min(width, height):
        raise ValueError(f'Square side {side} exceeds image dimensions {(width, height)}')

    forb_ii = _integral_image(np.asarray(forbidden_mask, dtype=bool))
    forb_counts = _window_sums(forb_ii, side, 0, height - side, 0, width - side)
    clean = forb_counts == 0
    if not np.any(clean):
        raise ValueError(f'No in-bounds {side}x{side} window avoids forbidden_mask')

    if allowed_mask is not None:
        outside_ii = _integral_image(~np.asarray(allowed_mask, dtype=bool))
        outside_counts = _window_sums(outside_ii, side, 0, height - side, 0, width - side)
        min_out = int(outside_counts[clean].min())
        cand_mask = clean & (outside_counts == min_out)
    else:
        cand_mask = clean

    rel_ys, rel_xs = np.nonzero(cand_mask)
    ax, ay = float(anchor[0]), float(anchor[1])
    dist2 = (rel_xs + side / 2.0 - ax) ** 2 + (rel_ys + side / 2.0 - ay) ** 2
    idx = int(np.lexsort((rel_xs, rel_ys, dist2))[0])
    return Square(int(rel_xs[idx]), int(rel_ys[idx]), side), True


def matched_background_square_min_leakage(
    side,
    anchor,
    hard_forbidden,
    soft_forbidden,
    width=512,
    height=512,
):
    """Place a background square near anchor, avoiding hard_forbidden and minimizing soft_forbidden leakage."""
    side = int(side)
    if side <= 0:
        return Square(0, 0, 0), False, 0
    if side > min(width, height):
        raise ValueError(f'Square side {side} exceeds image dimensions {(width, height)}')

    hard_mask = np.asarray(hard_forbidden, dtype=bool)
    soft_mask = np.asarray(soft_forbidden, dtype=bool)
    try:
        sq, shifted = matched_background_square_flexible(
            side,
            anchor,
            forbidden_mask=(hard_mask | soft_mask),
            allowed_mask=None,
            allow_shift=True,
            width=width,
            height=height,
        )
        return sq, shifted, 0
    except ValueError:
        pass

    hard_ii = _integral_image(hard_mask)
    hard_counts = _window_sums(hard_ii, side, 0, height - side, 0, width - side)
    clean_hard = hard_counts == 0
    if not np.any(clean_hard):
        raise ValueError(f'No in-bounds {side}x{side} window avoids hard_forbidden')

    soft_ii = _integral_image(soft_mask)
    soft_counts = _window_sums(soft_ii, side, 0, height - side, 0, width - side)
    min_soft = int(soft_counts[clean_hard].min())
    cand_mask = clean_hard & (soft_counts == min_soft)
    rel_ys, rel_xs = np.nonzero(cand_mask)
    ax, ay = float(anchor[0]), float(anchor[1])
    dist2 = (rel_xs + side / 2.0 - ax) ** 2 + (rel_ys + side / 2.0 - ay) ** 2
    idx = int(np.lexsort((rel_xs, rel_ys, dist2))[0])
    return Square(int(rel_xs[idx]), int(rel_ys[idx]), side), True, min_soft


def best_wrist_background_square(
    side,
    forbidden_mask,
    preferred_mask=None,
    width=512,
    height=512,
    prefer_position='periphery',
):
    """Find the cleanest in-bounds square of given side for dynamic wrist background controls."""
    side = int(side)
    if prefer_position not in ('periphery', 'center'):
        raise ValueError(f'Unknown prefer_position: {prefer_position}')
    if side <= 0:
        return Square(0, 0, 0), True
    if side > min(width, height):
        raise ValueError(f'Square side {side} exceeds image dimensions {(width, height)}')

    forb_ii = _integral_image(forbidden_mask)
    forb_counts = _window_sums(forb_ii, side, 0, height - side, 0, width - side)
    min_forb = int(forb_counts.min())
    cand_mask = forb_counts == min_forb
    rel_ys, rel_xs = np.nonzero(cand_mask)

    if preferred_mask is not None:
        pref_ii = _integral_image(preferred_mask)
        pref_counts = _window_sums(pref_ii, side, 0, height - side, 0, width - side)[rel_ys, rel_xs]
    else:
        pref_counts = np.zeros(len(rel_ys), dtype=np.int64)

    dist2 = (rel_xs + side / 2.0 - width / 2.0) ** 2 + (rel_ys + side / 2.0 - height / 2.0) ** 2
    dist_key = -dist2 if prefer_position == 'periphery' else dist2
    idx = int(np.lexsort((rel_xs, rel_ys, dist_key, -pref_counts))[0])
    return Square(int(rel_xs[idx]), int(rel_ys[idx]), side), (min_forb == 0)


def cap_square_side(square: Square, max_side: int, target_mask=None, width=512, height=512) -> Square:
    """Cap a square's side to max_side, centering on target_mask pixels inside the square if available."""
    max_side = int(max_side)
    if max_side <= 0:
        return Square(0, 0, 0)
    if square.side <= max_side:
        return square
    new_side = min(max_side, width, height)
    cx = square.x0 + square.side / 2.0
    cy = square.y0 + square.side / 2.0
    if target_mask is not None:
        ys, xs = np.nonzero(
            target_mask[square.y0 : square.y0 + square.side, square.x0 : square.x0 + square.side]
        )
        if len(xs) > 0:
            cx = square.x0 + float(xs.mean()) + 0.5
            cy = square.y0 + float(ys.mean()) + 0.5
    x0 = int(round(cx - new_side / 2.0))
    y0 = int(round(cy - new_side / 2.0))
    x0 = max(0, min(width - new_side, x0))
    y0 = max(0, min(height - new_side, y0))
    return Square(x0, y0, new_side)


def mask_diagnostics(square, semantic_masks, target_role):
    """Compute complete coverage and overlap diagnostics for a Square against semantic masks."""
    if square is None:
        return None
    x0, y0, x1, y1 = square.bbox
    region = np.s_[y0:y1, x0:x1]
    manip = semantic_masks['manipulated_object']
    dest = semantic_masks['placement_destination']
    target = semantic_masks[target_role]
    bowl_cov = float(manip[region].sum() / manip.sum()) if manip.any() else 0.0
    plate_cov = float(dest[region].sum() / dest.sum()) if dest.any() else 0.0
    target_cov = float(target[region].sum() / target.sum()) if target.any() else 0.0

    # Determine exact object names from target_role
    manip_names = {k for k, v in semantic_masks['per_object'].items() if np.array_equal(v, manip)}
    dest_names = {k for k, v in semantic_masks['per_object'].items() if np.array_equal(v, dest)}
    if target_role == 'manipulated_object':
        self_names = manip_names
        other_task_pixels = int(dest[region].sum())
    elif target_role == 'placement_destination':
        self_names = dest_names
        other_task_pixels = int(manip[region].sum())
    else:
        self_names = manip_names | dest_names
        other_task_pixels = 0

    other_breakdown = {}
    for name, mask in sorted(semantic_masks['per_object'].items()):
        if name in self_names:
            continue
        cnt = int(mask[region].sum())
        if cnt:
            other_breakdown[name] = cnt

    table_px = int(semantic_masks['tabletop'][region].sum())
    return {
        **square.to_dict(),
        'target_coverage': target_cov,
        'bowl_coverage': bowl_cov,
        'plate_coverage': plate_cov,
        'other_task_object_pixels': other_task_pixels,
        'other_named_object_pixels': int(sum(other_breakdown.values())),
        'other_named_objects_breakdown': other_breakdown,
        'robot_pixels': int(semantic_masks['robot'][region].sum()),
        'tabletop_pixels': table_px,
        'non_tabletop_pixels': int(square.area - table_px),
    }

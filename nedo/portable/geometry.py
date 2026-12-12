"""Vectorized PyTorch ports of the geometric Warp/Triton device functions used by NeDO.

Every function mirrors the branch structure and arithmetic of its Warp/Triton counterpart, evaluated
elementwise over a batch: vectors are ``(..., 3)`` float32 tensors and scalars are ``(...)`` tensors.
"""
import torch

from ..backend import supports_float64

SMALL_LEN_EPS = 1.0e-9
SEPARATION_EPS = 1.0e-6
FP32_EPS = 1.1920929e-7
ULP_FACTOR = 4.0


def dot(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def length_sq(a):
    return dot(a, a)


def length(a):
    return torch.sqrt(dot(a, a))


def cross(a, b):
    ax, ay, az = a.unbind(-1)
    bx, by, bz = b.unbind(-1)
    return torch.stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx), dim=-1)


def vmax(a):
    """Largest component of a vector."""
    return torch.maximum(torch.maximum(a[..., 0], a[..., 1]), a[..., 2])


def vmin(a):
    return torch.minimum(torch.minimum(a[..., 0], a[..., 1]), a[..., 2])


def where3(mask, a, b):
    return torch.where(mask[..., None], a, b)


def clamp01(x):
    return x.clamp(0.0, 1.0)


def diff_product(a, b, c, d):
    """Accurate ``a * b - c * d`` (Warp/Triton use Kahan's FMA algorithm)."""
    if supports_float64(a.device):
        return (a.double() * b.double() - c.double() * d.double()).to(a.dtype)
    # No float64 (Apple MPS): Dekker's error-free products give the same accuracy without FMA.
    ab, ab_err = _two_product(a, b)
    cd, cd_err = _two_product(c, d)
    return (ab - cd) + (ab_err - cd_err)


def _split(x):
    t = x * 4097.0  # 2**12 + 1 splits a float32 mantissa into two 12-bit halves
    hi = t - (t - x)
    return hi, x - hi


def _two_product(a, b):
    p = a * b
    a_hi, a_lo = _split(a)
    b_hi, b_lo = _split(b)
    err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo
    return p, err


def separation_eps(scale):
    return torch.clamp_min(ULP_FACTOR * FP32_EPS * scale, SEPARATION_EPS)


# ----------------------------------------------------------------------------------------------------
# Closest points
# ----------------------------------------------------------------------------------------------------

def triangle_closest_point(a, b, c, p):
    """Port of ``nedo.collision.body.triangle_closest_point``: returns (closest point, barycentric)."""
    ab = b - a
    ac = c - a
    normal = cross(ab, ac)
    area_sq = length_sq(normal)
    ap = p - a
    v = dot(cross(ap, ac), normal) / area_sq
    w = dot(cross(ab, ap), normal) / area_sq
    u = 1.0 - v - w
    inside = (area_sq > 0.0) & (torch.minimum(torch.minimum(u, v), w) >= 0.0)
    interior = a + v[..., None] * ab + w[..., None] * ac

    zeros = torch.zeros_like(u)
    ones = torch.ones_like(u)
    closest = a
    bary = torch.stack((ones, zeros, zeros), dim=-1)
    best = length_sq(p - a)
    corners = (a, b, c)
    for i in range(3):
        j = (i + 1) % 3
        edge = corners[j] - corners[i]
        edge_sq = length_sq(edge)
        t = clamp01(dot(p - corners[i], edge) / edge_sq)
        point = corners[i] + t[..., None] * edge
        distance = length_sq(p - point)
        better = (edge_sq > 0.0) & (distance < best)
        best = torch.where(better, distance, best)
        closest = where3(better, point, closest)
        weights = [zeros, zeros, zeros]
        weights[i] = 1.0 - t
        weights[j] = t
        bary = where3(better, torch.stack(weights, dim=-1), bary)
    closest = where3(inside, interior, closest)
    bary = where3(inside, torch.stack((u, v, w), dim=-1), bary)
    return closest, bary


def closest_point_to_triangle(a, b, c, p):
    """Port of Warp's native ``closest_point_to_triangle``: returns barycentric (u, v) of a and b."""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = dot(ab, ap)
    d2 = dot(ac, ap)
    bp = p - b
    d3 = dot(ab, bp)
    d4 = dot(ac, bp)
    vc = d1 * d4 - d3 * d2
    cp = p - c
    d5 = dot(ab, cp)
    d6 = dot(ac, cp)
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = 1.0 / (va + vb + vc)

    # Default: interior.
    v = vb * denom
    w = vc * denom
    # Evaluate regions in reverse order of precedence so earlier tests win.
    region_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    w_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
    v = torch.where(region_bc, 1.0 - w_bc, v)
    w = torch.where(region_bc, w_bc, w)
    region_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    v = torch.where(region_ac, 0.0, v)
    w = torch.where(region_ac, d2 / (d2 - d6), w)
    region_c = (d6 >= 0.0) & (d5 <= d6)
    v = torch.where(region_c, 0.0, v)
    w = torch.where(region_c, 1.0, w)
    region_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    v = torch.where(region_ab, d1 / (d1 - d3), v)
    w = torch.where(region_ab, 0.0, w)
    region_b = (d3 >= 0.0) & (d4 <= d3)
    v = torch.where(region_b, 1.0, v)
    w = torch.where(region_b, 0.0, w)
    region_a = (d1 <= 0.0) & (d2 <= 0.0)
    v = torch.where(region_a, 0.0, v)
    w = torch.where(region_a, 0.0, w)
    u = 1.0 - v - w
    return u, v


def closest_point_edge_edge(p1, q1, p2, q2, epsilon):
    """Port of Warp's native ``closest_point_edge_edge``: returns segment parameters (s, t)."""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = dot(d1, d1)
    e = dot(d2, d2)
    f = dot(d2, r)
    c = dot(d1, r)
    b = dot(d1, d2)
    degen1 = a <= epsilon
    degen2 = e <= epsilon

    denom = diff_product(a, e, b, b)
    num = diff_product(b, f, c, e)
    s_init = torch.where(denom > 0.0, clamp01(num / denom), torch.zeros_like(a))
    t_init = (b * s_init + f) / e
    s_gen = torch.where(t_init < 0.0, clamp01(-c / a), torch.where(t_init > 1.0, clamp01((b - c) / a), s_init))
    t_gen = torch.where(t_init < 0.0, torch.zeros_like(a), torch.where(t_init > 1.0, torch.ones_like(a), t_init))

    s = torch.where(degen2, clamp01(-c / a), s_gen)
    t = torch.where(degen2, torch.zeros_like(a), t_gen)
    s = torch.where(degen1, torch.zeros_like(a), s)
    t = torch.where(degen1, clamp01(f / e), t)
    both = degen1 & degen2
    s = torch.where(both, torch.zeros_like(a), s)
    t = torch.where(both, torch.zeros_like(a), t)
    return s, t


# ----------------------------------------------------------------------------------------------------
# Triton narrow phase (nedo.collision.hash_kernels)
# ----------------------------------------------------------------------------------------------------

def segment_distance(p, q, c, d, eps):
    u = q - p
    v = d - c
    r = p - c
    a = dot(u, u)
    e = dot(v, v)
    f = dot(v, r)
    cc = dot(u, r)
    b = dot(u, v)
    denom = diff_product(a, e, b, b)
    zero = torch.zeros_like(a)
    s = torch.where(denom > 0, clamp01(diff_product(b, f, cc, e) / denom), zero)
    t = (b * s + f) / e
    s = torch.where(t < 0, clamp01(-cc / a), torch.where(t > 1, clamp01((b - cc) / a), s))
    t = clamp01(t)
    s = torch.where(e <= eps, clamp01(-cc / a), s)
    s = torch.where(a <= eps, zero, s)
    t = torch.where(a <= eps, clamp01(f / e), t)
    t = torch.where(e <= eps, zero, t)
    x = t[..., None] * v - s[..., None] * u - r
    return torch.sqrt(dot(x, x))


def point_segment_sq(p, a, b):
    d = b - a
    denom = dot(d, d)
    t = torch.where(denom > 0, clamp01(dot(p - a, d) / denom), torch.zeros_like(denom))
    x = p - (t[..., None] * d + a)
    return dot(x, x)


def triangle_distance(p, a, b, c):
    u = b - a
    v = c - a
    n = cross(u, v)
    area = dot(n, n)
    r = p - a
    bv = dot(cross(r, v), n) / area
    bw = dot(cross(u, r), n) / area
    inside = (area > 0) & (bv >= 0) & (bw >= 0) & (1.0 - bv - bw >= 0)
    x = p - (a + bv[..., None] * u + bw[..., None] * v)
    best = torch.where(inside, dot(x, x), torch.full_like(area, float("inf")))
    best = torch.minimum(best, point_segment_sq(p, a, b))
    best = torch.minimum(best, point_segment_sq(p, a, c))
    best = torch.minimum(best, point_segment_sq(p, b, c))
    return torch.sqrt(best)


# ----------------------------------------------------------------------------------------------------
# Separating planes (nedo.collision.separators)
# ----------------------------------------------------------------------------------------------------

def _certify_separator(raw_n, pos_verts, neg_verts):
    norm = length(raw_n)
    ok_len = norm > SMALL_LEN_EPS
    n = raw_n / torch.where(ok_len, norm, torch.ones_like(norm))[..., None]
    n = where3(ok_len, n, torch.zeros_like(n))
    origin = neg_verts[0]
    pos_min = dot(n, pos_verts[0] - origin)
    for vertex in pos_verts[1:]:
        pos_min = torch.minimum(pos_min, dot(n, vertex - origin))
    support = origin
    neg_max = torch.zeros_like(pos_min)
    for vertex in neg_verts[1:]:
        proj = dot(n, vertex - origin)
        higher = proj > neg_max
        neg_max = torch.where(higher, proj, neg_max)
        support = where3(higher, vertex, support)
    gap = pos_min - neg_max
    gap = torch.where(ok_len, gap, torch.zeros_like(gap))
    support = where3(ok_len, support, origin)
    return ok_len & (gap > 0.0), n, support, gap


def _certify_unoriented(axis, pos_verts, neg_verts):
    valid, n, support, gap = _certify_separator(axis, pos_verts, neg_verts)
    valid2, n2, support2, gap2 = _certify_separator(-axis, pos_verts, neg_verts)
    return (valid | valid2, where3(valid, n, n2), where3(valid, support, support2),
            torch.where(valid, gap, gap2))


def _feature_cross(u, v):
    u2 = length_sq(u)
    v2 = length_sq(v)
    c = cross(u, v)
    c2 = length_sq(c)
    ok = (u2 > SMALL_LEN_EPS * SMALL_LEN_EPS) & (v2 > SMALL_LEN_EPS * SMALL_LEN_EPS) & (c2 > 1.0e-8 * u2 * v2)
    result = c / torch.sqrt(torch.where(ok, c2, torch.ones_like(c2)))[..., None]
    return where3(ok, result, torch.zeros_like(c))


def _closest_on_segment(p, a, b):
    d = b - a
    d2 = length_sq(d)
    near_a = length_sq(p - a) <= length_sq(p - b)
    ta = clamp01(dot(p - a, d) / d2)
    tb = clamp01(dot(p - b, -d) / d2)
    result = where3(near_a, a + ta[..., None] * d, b - tb[..., None] * d)
    return where3(d2 <= SMALL_LEN_EPS * SMALL_LEN_EPS, a, result)


def _select_best(candidates, best):
    best_n, best_support, best_gap = best
    for valid, n, support, gap in candidates:
        better = valid & (gap > best_gap)
        best_n = where3(better, n, best_n)
        best_support = where3(better, support, best_support)
        best_gap = torch.where(better, gap, best_gap)
    return best_n, best_support, best_gap


def vt_separator(v, a, b, c, eps):
    pos = (v,)
    tri = (a, b, c)
    closest, _ = triangle_closest_point(a, b, c, v)
    valid, n0, support0, gap0 = _certify_unoriented(v - closest, pos, tri)
    early = valid & (gap0 >= 2.0 * eps)
    best = (where3(valid, n0, torch.zeros_like(n0)), where3(valid, support0, a),
            torch.where(valid, gap0, torch.zeros_like(gap0)))
    face_n = _feature_cross(b - a, c - a)
    axes = (face_n, cross(face_n, b - a), cross(face_n, c - a), cross(face_n, c - b))
    best_n, best_support, best_gap = _select_best((_certify_unoriented(axis, pos, tri) for axis in axes), best)
    return (where3(early, n0, best_n), where3(early, support0, best_support),
            torch.where(early, gap0, best_gap))


def ee_separator(a0, a1, b0, b1, eps):
    ea = (a0, a1)
    eb = (b0, b1)
    da = a1 - a0
    db = b1 - b0
    s, t = closest_point_edge_edge(a0, a1, b0, b1, SMALL_LEN_EPS * SMALL_LEN_EPS)
    axis0 = a0 + s[..., None] * da - b0 - t[..., None] * db
    valid, n0, support0, gap0 = _certify_unoriented(axis0, ea, eb)
    early = valid & (gap0 >= 2.0 * eps)
    best = (n0, support0, torch.where(valid, gap0, torch.zeros_like(gap0)))
    da2 = length_sq(da)
    db2 = length_sq(db)
    zero3 = torch.zeros_like(axis0)
    axis6 = where3(da2 > SMALL_LEN_EPS * SMALL_LEN_EPS, axis0 - (dot(axis0, da) / da2)[..., None] * da, zero3)
    axis7 = where3(db2 > SMALL_LEN_EPS * SMALL_LEN_EPS, axis0 - (dot(axis0, db) / db2)[..., None] * db, zero3)
    axes = (
        _feature_cross(db, da),
        a0 - _closest_on_segment(a0, b0, b1),
        a1 - _closest_on_segment(a1, b0, b1),
        _closest_on_segment(b0, a0, a1) - b0,
        _closest_on_segment(b1, a0, a1) - b1,
        axis6,
        axis7,
    )
    best_n, best_support, best_gap = _select_best((_certify_unoriented(axis, ea, eb) for axis in axes), best)
    return (where3(early, n0, best_n), where3(early, support0, best_support),
            torch.where(early, gap0, best_gap))


def division_plane(n, support, gap, pos_approach, neg_approach, eps):
    total = pos_approach + neg_approach
    ratio = torch.where(total > 0.0, neg_approach / torch.where(total > 0.0, total, 1.0), 0.5)
    lo = torch.clamp_min(eps / gap, 0.05)
    ratio = torch.minimum(torch.maximum(ratio, lo), 1.0 - lo)
    ratio = torch.where(gap >= 2.0 * eps, ratio, 0.5)
    return support + (ratio * gap)[..., None] * n


def plane_truncation_t(v, dv, n, d, gamma, min_dist):
    s0 = dot(n, v - d) - min_dist
    s1 = s0 + dot(n, dv)
    one = torch.ones_like(s0)
    behind = torch.where(s1 >= s0, one, torch.zeros_like(s0))
    crossing = clamp01(s0 / (s0 - s1) * gamma)
    ahead = torch.where(s1 >= 0.0, one, crossing)
    return torch.where(s0 < 0.0, behind, ahead)


def _max_abs(a):
    return vmax(a.abs())


def _pair_eps(a, b, c, d):
    first = torch.maximum(_max_abs(a), _max_abs(b))
    second = torch.maximum(_max_abs(c), _max_abs(d))
    return separation_eps(torch.clamp_min(torch.maximum(first, second), 1.0))


def vt_division_plane(v, dv, t0, dt0, t1, dt1, t2, dt2):
    eps = _pair_eps(v, t0, t1, t2)
    n, support, gap = vt_separator(v, t0, t1, t2, eps)
    v_approach = torch.clamp_min(-dot(n, dv), 0.0)
    t_approach = torch.clamp_min(torch.maximum(torch.maximum(dot(n, dt0), dot(n, dt1)), dot(n, dt2)), 0.0)
    plane = division_plane(n, support, gap, v_approach, t_approach, eps)
    return gap > 0.0, n, plane, eps


def ee_division_plane(a0, da0, a1, da1, b0, db0, b1, db1):
    eps = _pair_eps(a0, a1, b0, b1)
    n, support, gap = ee_separator(a0, a1, b0, b1, eps)
    a_approach = torch.clamp_min(torch.maximum(-dot(n, da0), -dot(n, da1)), 0.0)
    b_approach = torch.clamp_min(torch.maximum(dot(n, db0), dot(n, db1)), 0.0)
    plane = division_plane(n, support, gap, a_approach, b_approach, eps)
    return gap > 0.0, n, plane, eps

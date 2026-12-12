"""Pure PyTorch port of the physical incremental potential (``nedo.energy``)."""
import torch
from torch.autograd.function import once_differentiable

from ..config import SolverConfig
from ..energy.terms import TERM_NAMES, stretching_coefficients
from .geometry import (
    closest_point_edge_edge,
    cross,
    dot,
    length,
    length_sq,
    separation_eps,
    triangle_closest_point,
    vmax,
    where3,
)

_INERTIA, _STRETCHING, _BENDING, _GRAVITY, _BODY_CONTACT, _BODY_FRICTION, _CLOTH_CONTACT, _CLOTH_FRICTION = range(8)


def contact_potential(distance, radius, stiffness):
    penetration = torch.clamp_min(radius - distance, 0.0)
    load = stiffness * (penetration / radius) * penetration
    return load * penetration / 3.0, load


def friction_work(relative, normal, load, epsilon):
    tangent = relative - dot(relative, normal)[..., None] * normal
    distance = length(tangent)
    ratio = torch.clamp_max(distance / epsilon, 1.0)
    sliding = distance < epsilon
    value = torch.where(sliding, load * distance * ratio * (1.0 - ratio / 3.0), load * (distance - epsilon / 3.0))
    derivative = torch.where(sliding, load * ratio * (2.0 - ratio), load)
    moving = distance > 0.0
    gradient = derivative[..., None] * (tangent / torch.where(moving, distance, 1.0)[..., None])
    gradient = gradient - dot(gradient, normal)[..., None] * normal
    gradient = where3(moving, gradient, torch.zeros_like(gradient))
    return value, gradient


def _scatter(out, index, values):
    out.index_add_(0, index.reshape(-1).long(), values.reshape(-1, values.shape[-1]))


def body_contact_terms(x, current, points, displacement, normals, radius, stiffness, friction, epsilon):
    """Per-vertex body contact/friction energies and gradients summed over collider shapes."""
    x_s = x[:, None]
    gap = dot(x_s - points, normals)
    value, load = contact_potential(gap, radius, stiffness)
    active = load > 0.0
    relative = x_s - current[:, None] - displacement
    work, slip = friction_work(relative, normals, friction * load, epsilon)
    zero = torch.zeros_like(value)
    energy = torch.where(active, value, zero).sum(1)
    work = torch.where(active, work, zero).sum(1)
    contact_gradient = -torch.where(active[..., None], load[..., None] * normals, torch.zeros_like(normals)).sum(1)
    slip_gradient = torch.where(active[..., None], slip, torch.zeros_like(slip)).sum(1)
    return energy, work, contact_gradient, slip_gradient


def stretching(a, b, dm, area, mu, bulk, slope, compute_values=True, compute_gradients=True):
    dm00, dm10, dm01, dm11 = (dm[:, 0, 0, None], dm[:, 1, 0, None], dm[:, 0, 1, None], dm[:, 1, 1, None])
    f0 = a * dm00 + b * dm10
    f1 = a * dm01 + b * dm11
    c = cross(f0, f1)
    determinant = dot(c, c)
    ratio = torch.sqrt(torch.clamp_min(determinant, 1e-20))
    degenerate = determinant < 1e-20
    value = g1 = g2 = None
    if compute_values:
        invariant = dot(f0, f0) + dot(f1, f1)
        density = 0.5 * mu * (invariant - 2.0 * ratio) + 0.5 * bulk * (ratio - 1.0) * (ratio - 1.0)
        density = torch.where(degenerate, density + slope * (determinant - 1e-20), density)
        value = area * density
    if compute_gradients:
        derivative = (bulk * (ratio - 1.0) - mu) / (2.0 * ratio)
        derivative = torch.where(degenerate, torch.full_like(derivative, slope), derivative)[:, None]
        p0 = area[:, None] * (mu * f0 + 2.0 * derivative * cross(f1, c))
        p1 = area[:, None] * (mu * f1 + 2.0 * derivative * cross(c, f0))
        g1 = p0 * dm00 + p1 * dm01
        g2 = p0 * dm10 + p1 * dm11
    return value, g1, g2


def _normal_derivative(normal, size, gradient):
    return (gradient - normal * dot(normal, gradient)[..., None]) / size[..., None]


def bending(x0, x1, x2, x3, weight, compute_values=True, compute_gradients=True):
    a, b, c, d = x2 - x0, x3 - x0, x3 - x1, x2 - x1
    first, second, edge = cross(a, b), cross(c, d), x3 - x2
    al, bl, el = length(first), length(second), length(edge)
    valid = (al >= 1e-6) & (bl >= 1e-6) & (el >= 1e-6)
    one = torch.ones_like(al)
    al_s, bl_s, el_s = torch.where(valid, al, one), torch.where(valid, bl, one), torch.where(valid, el, one)
    n1, n2, tangent = first / al_s[:, None], second / bl_s[:, None], edge / el_s[:, None]
    c12 = cross(n1, n2)
    cosine, sine = dot(n1, n2), dot(tangent, c12)
    angle = torch.atan2(sine, cosine)
    value = grads = None
    if compute_values:
        value = torch.where(valid, 0.5 * weight * angle * angle, torch.zeros_like(angle))
    if compute_gradients:
        scale = weight * angle / (cosine * cosine + sine * sine)
        dc, ds = (-sine * scale)[:, None], (cosine * scale)[:, None]
        g1 = _normal_derivative(n1, al_s, dc * n2 + ds * cross(n2, tangent))
        g2 = _normal_derivative(n2, bl_s, dc * n1 + ds * cross(tangent, n1))
        ge = _normal_derivative(tangent, el_s, ds * c12)
        ga, gb, gc, gd = cross(b, g1), cross(g1, a), cross(d, g2), cross(g2, c)
        grads = [-ga - gb, -gc - gd, ga + gd - ge, gb + gc + ge]
        grads = [where3(valid, g, torch.zeros_like(g)) for g in grads]
    return value, grads


def vt_cull_and_closest(point, a, b, c, radius):
    lower = torch.minimum(a, torch.minimum(b, c))
    upper = torch.maximum(a, torch.maximum(b, c))
    magnitude = torch.clamp_min(torch.maximum(vmax(point.abs()), torch.maximum(vmax(lower.abs()), vmax(upper.abs()))), 1.0)
    cutoff = radius + 40.0 * separation_eps(magnitude)
    gap = torch.clamp_min(torch.maximum(lower - point, point - upper), 0.0)
    hit = dot(gap, gap) <= cutoff * cutoff
    ab, ac = b - a, c - a
    axis = cross(ab, ac)
    axis_squared = length_sq(axis)
    edge_squared = torch.maximum(length_sq(ab), torch.maximum(length_sq(ac), length_sq(c - b)))
    point_axis = dot(point - a, axis)
    b_axis, c_axis = dot(ab, axis), dot(ac, axis)
    lower_axis = torch.clamp_max(torch.minimum(b_axis, c_axis), 0.0)
    upper_axis = torch.clamp_min(torch.maximum(b_axis, c_axis), 0.0)
    separation_axis = torch.clamp_min(torch.maximum(lower_axis - point_axis, point_axis - upper_axis), 0.0)
    culled = (axis_squared > 1.e-6 * edge_squared * edge_squared) & (
        separation_axis * separation_axis > cutoff * cutoff * axis_squared)
    hit = hit & ~culled
    closest, bary = triangle_closest_point(a, b, c, point)
    return hit, point - closest, bary


def ee_cull_and_closest(a, b, c, d, radius, edge_epsilon):
    lower1, upper1 = torch.minimum(a, b), torch.maximum(a, b)
    lower2, upper2 = torch.minimum(c, d), torch.maximum(c, d)
    magnitude = torch.clamp_min(torch.maximum(vmax(lower1.abs()), vmax(upper1.abs())), 1.0)
    magnitude = torch.maximum(magnitude, torch.maximum(vmax(lower2.abs()), vmax(upper2.abs())))
    cutoff = radius + 40.0 * separation_eps(magnitude)
    gap = torch.clamp_min(torch.maximum(lower1 - upper2, lower2 - upper1), 0.0)
    hit = dot(gap, gap) <= cutoff * cutoff
    ab, cd = b - a, d - c
    axis = cross(ab, cd)
    axis_squared = length_sq(axis)
    b_axis = dot(ab, axis)
    c_axis, d_axis = dot(c - a, axis), dot(d - a, axis)
    separation_axis = torch.clamp_min(torch.maximum(
        torch.clamp_max(b_axis, 0.0) - torch.maximum(c_axis, d_axis),
        torch.minimum(c_axis, d_axis) - torch.clamp_min(b_axis, 0.0)), 0.0)
    culled = (axis_squared > 1.e-8 * length_sq(ab) * length_sq(cd)) & (
        separation_axis * separation_axis > cutoff * cutoff * axis_squared)
    hit = hit & ~culled
    s, t = closest_point_edge_edge(a, b, c, d, edge_epsilon)
    separation = (a + s[:, None] * ab) - (c + t[:, None] * cd)
    return hit, separation, s, t


def cloth_contact_terms(separation, ids, weights, x, current, radius, stiffness, friction, epsilon):
    """Returns (active, value, work, contact_force, slip_gradient, nonfinite_value)."""
    distance = length(separation)
    finite = torch.isfinite(distance)
    active = finite & (distance < radius)
    value, load = contact_potential(distance, radius, stiffness)
    positive = distance > 0.0
    normal = separation / torch.where(positive, distance, 1.0)[:, None]
    normal = where3(positive, normal, torch.zeros_like(normal))
    load = torch.where(positive, load, torch.zeros_like(load))
    relative = (weights[..., None] * (x[ids] - current[ids])).sum(1)
    work, slip = friction_work(relative, normal, friction * load, epsilon)
    contact_force = -load[:, None] * normal
    return active, value, work, contact_force, slip, torch.where(finite, torch.zeros_like(distance), distance)


def resolve_vt(x, faces, vertices, face_ids, radius):
    v = vertices.long()
    tri = faces[face_ids.long()].long()
    ids = torch.cat((v[:, None], tri), dim=1)
    hit, separation, bary = vt_cull_and_closest(x[v], x[tri[:, 0]], x[tri[:, 1]], x[tri[:, 2]], radius)
    weights = torch.cat((torch.ones_like(bary[:, :1]), -bary), dim=1)
    return hit, separation, ids, weights


def resolve_ee(x, edges, first_edges, second_edges, radius, edge_epsilon):
    e0 = edges[first_edges.long()].long()
    e1 = edges[second_edges.long()].long()
    ids = torch.cat((e0, e1), dim=1)
    hit, separation, s, t = ee_cull_and_closest(x[ids[:, 0]], x[ids[:, 1]], x[ids[:, 2]], x[ids[:, 3]],
                                                radius, edge_epsilon)
    weights = torch.stack((1.0 - s, s, t - 1.0, -t), dim=1)
    return hit, separation, ids, weights


def _primitive_spheres(x, primitives):
    pts = x[primitives.long()]
    lo = pts.amin(1)
    hi = pts.amax(1)
    center = 0.5 * (lo + hi)
    radius = length(pts - center[:, None]).amax(1)
    mag = torch.clamp_min(torch.maximum(vmax(lo.abs()), vmax(hi.abs())), 1.0)
    return center, radius + 1.0e-5 * mag


class EnergyTerms(torch.autograd.Function):
    @staticmethod
    def forward(ctx, candidate, values, gradients, node_ids):
        ctx.save_for_backward(gradients, node_ids)
        return values

    @staticmethod
    @once_differentiable
    def backward(ctx, weights):
        gradients, node_ids = ctx.saved_tensors
        weights = weights.reshape(-1, gradients.shape[0])
        if node_ids is None:
            result = (weights[0][:, None, None] * gradients).sum(0)
        else:
            result = (weights[node_ids.long()].T[..., None] * gradients).sum(0)
        return result, None, None, None


class Energy:
    """Physical incremental potential and analytical gradients (PyTorch implementation)."""

    is_stitch = False

    def __init__(self, model, solver_config: SolverConfig | None = None):
        self.model = model
        self.solver_config = solver_config or SolverConfig()
        self.bins = max(len(model.rest), len(model.faces), len(model.bending_indices))
        self.has_cloth_elasticity = model.tets is None
        self.faces = model.faces.long().contiguous()
        self.edges = model.edges.long().contiguous()
        self.hinges = model.bending_indices.long().contiguous()

    # -- helpers --------------------------------------------------------------------------------
    def _params(self, body_stiffness, cloth_stiffness):
        config = self.model.config
        material = self.model.material
        body_k = config.body_contact_stiffness if body_stiffness is None else body_stiffness
        cloth_k = config.cloth_contact_stiffness if cloth_stiffness is None else cloth_stiffness
        cloth_friction = material.friction if material.cloth_friction is None else material.cloth_friction
        return body_k, cloth_k, cloth_friction, config.friction_eps * config.dt

    @staticmethod
    def _active_pairs(pairs, pair_counts):
        if pairs is None:
            return None
        if pair_counts is None:
            return pairs.tensors()
        vt, ee = (int(v) for v in pair_counts.tolist())
        return pairs.vertex_ids[:vt], pairs.face_ids[:vt], pairs.edge_a[:ee], pairs.edge_b[:ee]

    def _elastic(self, x, values, gradients, compute_values, out_index=None):
        """Stretching + bending. ``gradients`` is a (N, 3) accumulator or a (8, N, 3) per-term table."""
        model = self.model
        mu = model.material.tri_ke
        bulk, slope = stretching_coefficients(model.material)
        faces = self.faces
        if len(faces):
            i, j, k = faces.unbind(1)
            value, g1, g2 = stretching(x[j] - x[i], x[k] - x[i], model.dm_inverse, model.face_area,
                                       mu, bulk, slope, compute_values, gradients is not None)
            if compute_values:
                values[_STRETCHING] = value.sum()
            if gradients is not None:
                target = gradients if gradients.ndim == 2 else gradients[_STRETCHING]
                _scatter(target, faces, torch.stack((-g1 - g2, g1, g2), dim=1))
        hinges = self.hinges
        if len(hinges):
            h = hinges.unbind(1)
            value, grads = bending(x[h[0]], x[h[1]], x[h[2]], x[h[3]], model.bending_weight,
                                   compute_values, gradients is not None)
            if compute_values:
                values[_BENDING] = value.sum()
            if gradients is not None:
                target = gradients if gradients.ndim == 2 else gradients[_BENDING]
                _scatter(target, hinges, torch.stack(grads, dim=1))

    def _cloth(self, x, current, pairs, radius, stiffness, friction, epsilon, values, gradients,
               *, sphere_cull):
        vertices, face_ids, first_edges, second_edges = pairs
        groups = []
        if len(vertices):
            if sphere_cull:
                center, r = _primitive_spheres(x, self.faces)
                f = face_ids.long()
                offset = x[vertices.long()] - center[f]
                r_lim = r[f] + radius
                near = dot(offset, offset) <= r_lim * r_lim
                vertices, face_ids = vertices[near], face_ids[near]
            groups.append(resolve_vt(x, self.faces, vertices, face_ids, radius))
        if len(first_edges):
            if sphere_cull:
                center, r = _primitive_spheres(x, self.edges)
                a, b = first_edges.long(), second_edges.long()
                offset = center[a] - center[b]
                r_lim = r[a] + r[b] + radius
                near = dot(offset, offset) <= r_lim * r_lim
                first_edges, second_edges = first_edges[near], second_edges[near]
            groups.append(resolve_ee(x, self.edges, first_edges, second_edges, radius,
                                     self.solver_config.edge_eps))
        for hit, separation, ids, weights in groups:
            if not len(ids):
                continue
            active, value, work, force, slip, nonfinite = cloth_contact_terms(
                separation, ids, weights, x, current, radius, stiffness, friction, epsilon)
            active = hit & active
            if values is not None:
                zero = torch.zeros_like(value)
                values[_CLOTH_CONTACT] += (torch.where(active, value, zero)
                                           + torch.where(hit, nonfinite, zero)).sum()
                values[_CLOTH_FRICTION] += torch.where(active, work, zero).sum()
            if gradients is not None:
                keep = active[:, None, None]
                if gradients.ndim == 2:
                    contrib = torch.where(keep, weights[..., None] * (force + slip)[:, None], 0.0)
                    _scatter(gradients, ids, contrib)
                else:
                    _scatter(gradients[_CLOTH_CONTACT], ids,
                             torch.where(keep, weights[..., None] * force[:, None], 0.0))
                    _scatter(gradients[_CLOTH_FRICTION], ids,
                             torch.where(keep, weights[..., None] * slip[:, None], 0.0))

    # -- public API -----------------------------------------------------------------------------
    @torch.no_grad()
    def _evaluate(self, candidate, inertial, current, body_contact=None,
                  *, cloth_pairs, cloth_stiffness=None, body_stiffness=None, compute_gradients=True):
        model = self.model
        config = model.config
        material = model.material
        body_k, cloth_k, cloth_friction, epsilon = self._params(body_stiffness, cloth_stiffness)
        x = candidate
        dt = config.dt
        values = x.new_zeros(8)
        gradients = x.new_zeros((8, len(x), 3)) if compute_gradients else None
        mass = model.vertex_mass
        displacement = x - inertial
        values[_INERTIA] = (mass * dot(displacement, displacement) / (2.0 * dt * dt)).sum()
        values[_GRAVITY] = (config.gravity * mass * x[:, 1]).sum()
        if compute_gradients:
            gradients[_INERTIA] = mass[:, None] * displacement / (dt * dt)
            gradients[_GRAVITY, :, 1] = config.gravity * mass
        if body_contact is not None and len(body_contact.collision_points):
            energy, work, contact_grad, slip_grad = body_contact_terms(
                x, current, body_contact.collision_points, body_contact.collision_displacement,
                body_contact.collision_normals, config.body_contact_radius, body_k, material.friction, epsilon)
            values[_BODY_CONTACT] = energy.sum()
            values[_BODY_FRICTION] = work.sum()
            if compute_gradients:
                gradients[_BODY_CONTACT] = contact_grad
                gradients[_BODY_FRICTION] = slip_grad
        self._elastic(x, values, gradients, True)
        if cloth_k != 0.0 and cloth_pairs is not None:
            self._cloth(x, current, cloth_pairs.tensors(), config.cloth_contact_radius, cloth_k,
                        cloth_friction, epsilon, values, gradients, sphere_cull=False)
        return values, gradients

    def evaluate(self, candidate, *args, **kwargs):
        differentiate = torch.is_grad_enabled() and candidate.requires_grad
        values, gradients = self._evaluate(candidate, *args, compute_gradients=differentiate, **kwargs)
        if differentiate:
            values = EnergyTerms.apply(candidate, values, gradients, None)
        return values.sum(), dict(zip(TERM_NAMES, values.unbind()))

    @torch.no_grad()
    def gradient(self, candidate, inertial, current, body_contact=None,
                 *, cloth_pairs, cloth_stiffness=None, body_stiffness=None, pair_counts=None):
        model = self.model
        config = model.config
        material = model.material
        body_k, cloth_k, cloth_friction, epsilon = self._params(body_stiffness, cloth_stiffness)
        x = candidate
        mass = model.vertex_mass
        dt = config.dt
        gradient = mass[:, None] * (x - inertial) / (dt * dt)
        gradient[:, 1] += config.gravity * mass
        if body_contact is not None and len(body_contact.collision_points):
            _, _, contact_grad, slip_grad = body_contact_terms(
                x, current, body_contact.collision_points, body_contact.collision_displacement,
                body_contact.collision_normals, config.body_contact_radius, body_k, material.friction, epsilon)
            gradient += contact_grad + slip_grad
        if self.has_cloth_elasticity:
            self._elastic(x, None, gradient, False)
        if cloth_pairs is not None and cloth_k != 0.0:
            pairs = self._active_pairs(cloth_pairs, pair_counts)
            self._cloth(x, current, pairs, config.cloth_contact_radius, cloth_k, cloth_friction, epsilon,
                        None, gradient, sphere_cull=True)
        return gradient


class TetEnergy:
    """Stable Neo-Hookean tetrahedral elasticity added to the base physical objective."""

    is_stitch = False

    def __init__(self, base):
        model = base.model
        self.base = base
        self.model = model
        self.mu, self.lam = model.tet_material.lame
        self.tets = model.tets.long().contiguous()
        self.dm = model.tet_dm_inverse.contiguous()
        volume = model.tet_volume
        if model.tet_stiffness_scale is not None:
            volume = volume * model.tet_stiffness_scale
        self.volume = volume.contiguous()

    def _kinematics(self, x):
        i, j, k, l = self.tets.unbind(1)
        columns = torch.stack((x[j] - x[i], x[k] - x[i], x[l] - x[i]), dim=-1)
        f = columns @ self.dm
        f0, f1, f2 = f[..., 0], f[..., 1], f[..., 2]
        return f, f0, f1, f2, cross(f1, f2), cross(f2, f0), cross(f0, f1)

    @torch.no_grad()
    def evaluate(self, candidate, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, *args, **kwargs)
        mu, lam = self.mu, self.lam
        _, f0, f1, f2, c0, _, _ = self._kinematics(candidate)
        stretch = dot(f0, c0) - 1.0 - mu / lam
        invariant = dot(f0, f0) + dot(f1, f1) + dot(f2, f2)
        values = self.volume * (0.5 * mu * (invariant - 3.0) + 0.5 * lam * stretch * stretch - 0.5 * mu * mu / lam)
        elastic = values.sum()
        terms["tet_elasticity"] = elastic
        return value + elastic, terms

    @torch.no_grad()
    def gradient(self, candidate, *args, **kwargs):
        gradient = self.base.gradient(candidate, *args, **kwargs)
        mu, lam = self.mu, self.lam
        _, f0, f1, f2, c0, c1, c2 = self._kinematics(candidate)
        pressure = (lam * (dot(f0, c0) - 1.0 - mu / lam))[:, None]
        stress = torch.stack((mu * f0 + pressure * c0, mu * f1 + pressure * c1, mu * f2 + pressure * c2), dim=-1)
        h = self.volume[:, None, None] * stress @ self.dm.transpose(1, 2)
        gj, gk, gl = h[..., 0], h[..., 1], h[..., 2]
        _scatter(gradient, self.tets, torch.stack((-gj - gk - gl, gj, gk, gl), dim=1))
        return gradient


class StitchEnergy:
    is_stitch = True

    def __init__(self, base, indices, ratios, stiffness, attachment_ids, attachment_stiffness):
        self.base = base
        self.indices = indices.contiguous()
        self.ratios = ratios.contiguous()
        self.stiffness = stiffness
        self.attachment_ids = attachment_ids.contiguous()
        self.attachment_stiffness = attachment_stiffness
        self.targets = None

    def _constraints(self, x, gradient=None):
        if len(self.attachment_ids) and self.targets is None:
            raise ValueError("body attachment targets must be set before evaluation")
        values = x.new_zeros(2)
        if len(self.indices):
            i, j, k = self.indices.long().unbind(1)
            r = self.ratios[:, None]
            gap = (x[i] - x[j]) - r * (x[k] - x[j])
            values[0] = (0.5 * self.stiffness * dot(gap, gap)).sum()
            if gradient is not None:
                force = self.stiffness * gap
                _scatter(gradient, torch.stack((i, j, k), dim=1),
                         torch.stack((force, -(1.0 - r) * force, -r * force), dim=1))
        if len(self.attachment_ids):
            ids = self.attachment_ids.long()
            gap = x[ids] - self.targets
            values[1] = (0.5 * self.attachment_stiffness * dot(gap, gap)).sum()
            if gradient is not None:
                gradient.index_add_(0, ids, self.attachment_stiffness * gap)
        return values

    @torch.no_grad()
    def evaluate(self, candidate, *args, **kwargs):
        value, terms = self.base.evaluate(candidate, *args, **kwargs)
        values = self._constraints(candidate)
        terms["stitch"] = values[0]
        if len(self.attachment_ids):
            terms["attachment"] = values[1]
        return value + values.sum(), terms

    @torch.no_grad()
    def gradient(self, candidate, *args, **kwargs):
        gradient = self.base.gradient(candidate, *args, **kwargs)
        self._constraints(candidate, gradient)
        return gradient


@torch.no_grad()
def cross_contact(joint, cloth, body, stiffness, *, gradient: bool,
                  previous=None, radius=None, friction=0.0, current=None, out=None):
    """Body-vertex/cloth-face and cloth/body edge pair pressure (port of ``nedo.energy.contact``)."""
    model = joint.model
    pairs = joint.cross_pairs
    count = len(pairs.vertex_ids) + len(pairs.edge_a)
    if not count:
        if gradient:
            return torch.zeros_like(cloth) if out is None else out
        return cloth.new_zeros(())
    if current is None:
        current = torch.cat((cloth, body))
    if previous is None:
        previous = current
    if radius is None:
        radius = model.config.body_contact_radius
    smoothing = model.config.friction_eps * model.config.dt
    edge_eps = joint.solver_config.edge_eps
    faces = model.faces.long()
    edges = model.edges.long()
    zero = torch.zeros((), device=cloth.device, dtype=cloth.dtype)
    groups = []
    if len(pairs.vertex_ids):
        v = pairs.vertex_ids.long()
        tri = faces[pairs.face_ids.long()]
        ids = torch.cat((v[:, None], tri), dim=1)
        p, a, b, c = current[v], current[tri[:, 0]], current[tri[:, 1]], current[tri[:, 2]]
        lo = torch.minimum(a, torch.minimum(b, c))
        hi = torch.maximum(a, torch.maximum(b, c))
        gap = torch.clamp_min(torch.maximum(lo - p, p - hi), 0.0)
        near = dot(gap, gap) < radius * radius
        closest, bary = triangle_closest_point(a, b, c, p)
        weights = torch.cat((torch.ones_like(bary[:, :1]), -bary), dim=1)
        groups.append((near, ids, weights, p - closest))
    if len(pairs.edge_a):
        ids = torch.cat((edges[pairs.edge_a.long()], edges[pairs.edge_b.long()]), dim=1)
        a, b, c, d = (current[ids[:, n]] for n in range(4))
        lo0, hi0 = torch.minimum(a, b), torch.maximum(a, b)
        lo1, hi1 = torch.minimum(c, d), torch.maximum(c, d)
        gap = torch.clamp_min(torch.maximum(lo0 - hi1, lo1 - hi0), 0.0)
        near = dot(gap, gap) < radius * radius
        s, t = closest_point_edge_edge(a, b, c, d, edge_eps)
        weights = torch.stack((1.0 - s, s, t - 1.0, -t), dim=1)
        separation = (a + s[:, None] * (b - a)) - (c + t[:, None] * (d - c))
        groups.append((near, ids, weights, separation))

    output = (torch.zeros_like(cloth) if out is None else out) if gradient else []
    for near, ids, weights, separation in groups:
        distance = length(separation)
        active = near & (distance > 1.0e-9) & (distance < radius)
        normal = separation / torch.where(active, distance, 1.0)[:, None]
        value, load = contact_potential(distance, radius, stiffness)
        slip = (weights[..., None] * (current[ids] - previous[ids])).sum(1)
        work, slip_gradient = friction_work(slip, normal, friction * load, smoothing)
        if gradient:
            force = slip_gradient - load[:, None] * normal
            contrib = weights[..., None] * force[:, None]
            keep = active[:, None] & (ids < len(cloth))
            contrib = torch.where(keep[..., None], contrib, 0.0)
            output.index_add_(0, torch.where(keep, ids, 0).reshape(-1), contrib.reshape(-1, 3))
        else:
            output.append(torch.where(active, value + work, zero).sum())
    return output if gradient else torch.stack(output).sum()

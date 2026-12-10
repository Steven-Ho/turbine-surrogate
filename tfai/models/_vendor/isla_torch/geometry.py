"""Fixed-mesh triangle geometry for the portable ISLA volume path."""
import math

import torch


def triangle_data(triangles):
    centres = triangles.mean(1)
    cross = torch.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0], dim=-1)
    double_area = cross.norm(dim=-1)
    if bool((double_area <= 0).any()):
        raise ValueError("ISLA requires nondegenerate boundary triangles")
    normals = cross / double_area[:, None]
    areas = double_area * .5
    moment = (triangles - centres[:, None]).square().sum((1, 2)) / 12
    weights = areas / areas.sum()
    centre = (weights[:, None] * centres).sum(0)
    gauge = (2 * (weights * ((centres - centre).square().sum(-1) + moment)).sum()).sqrt()
    return centres, normals, areas, gauge


def _closest_offsets(points, triangles, normals):
    # Project to the triangle plane, or onto the closest of its three edges.
    a, b, c = triangles.unbind(dim=1)
    pa = points[:, None] - a
    ab, ac = b - a, c - a
    d00, d01, d11 = ab.square().sum(-1), (ab * ac).sum(-1), ac.square().sum(-1)
    d20, d21 = (pa * ab).sum(-1), (pa * ac).sum(-1)
    denominator = torch.cross(ab, ac, dim=-1).square().sum(-1)
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    plane = (pa * normals).sum(-1)
    offset = plane[..., None] * normals
    best = torch.where(inside, plane.square(), torch.full_like(plane, math.inf))
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        delta = points[:, None] - start
        fraction = ((delta * edge).sum(-1) / edge.square().sum(-1)).clamp(0, 1)
        candidate = delta - fraction[..., None] * edge
        squared = candidate.square().sum(-1)
        offset = torch.where((squared < best)[..., None], candidate, offset)
        best = torch.minimum(squared, best)
    return offset, best


def _solid_angles(points, triangles):
    a, b, c = (triangles[None] - points[:, None, None]).unbind(dim=2)
    la, lb, lc = (v.norm(dim=-1) for v in (a, b, c))
    numerator = (a * torch.cross(b, c, dim=-1)).sum(-1)
    denominator = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
    return 2 * torch.atan2(numerator, denominator)


@torch.no_grad()
def boundary_geometry(points, triangles, budget):
    """Signed distance and normal direction for static, consistently oriented meshes."""
    if points.requires_grad or triangles.requires_grad:
        raise ValueError("Portable ISLA v1 supports fixed boundary and query coordinates")
    points64 = points.double()
    triangles64 = triangles.double()
    centres, normals, areas, gauge = triangle_data(triangles64)
    volume = (areas * (normals * (centres - centres.mean(0))).sum(-1)).sum()
    sigma = torch.where(volume < 0, -1., 1.)
    tolerance = torch.finfo(points.dtype).eps * gauge * 2
    distances, directions = [], []
    face_chunk = min(len(triangles), max(1, budget))
    for queries in points64.split(max(1, budget // face_chunk)):
        best = queries.new_full((len(queries),), math.inf)
        offset = torch.zeros_like(queries)
        normal = torch.zeros_like(queries)
        winding = torch.zeros_like(best)
        row = torch.arange(len(queries), device=points.device)
        for faces, face_normals in zip(triangles64.split(face_chunk), normals.split(face_chunk)):
            delta, squared = _closest_offsets(queries, faces, face_normals)
            nearest, index = squared.min(dim=1)
            better = nearest < best
            offset = torch.where(better[:, None], delta[row, index], offset)
            normal = torch.where(better[:, None], face_normals[index], normal)
            best = torch.minimum(nearest, best)
            winding += _solid_angles(queries, faces).sum(dim=1) / (4 * math.pi)
        distance = best.sqrt()
        sign = torch.where(.5 * sigma - winding >= 0, 1., -1.)
        on_wall = distance <= tolerance
        direction = offset / distance.clamp_min(torch.finfo(distance.dtype).tiny)[:, None]
        distances.append(torch.where(on_wall, 0., sign * distance))
        directions.append(torch.where(on_wall[:, None], normal, sign[:, None] * direction))
    return torch.cat(distances).to(points.dtype), torch.cat(directions).to(points.dtype)

import torch
from trimesh.geometry import faces_to_edges
from trimesh.graph import connected_component_labels


def components(faces):
    """Split collider triangles into connected components (a single component returns ``[faces]``)."""
    triangles = faces.detach().cpu().numpy()
    vertex_labels = connected_component_labels(faces_to_edges(triangles))
    groups = {}
    for index, label in enumerate(vertex_labels[triangles[:, 0]]):
        groups.setdefault(label, []).append(index)
    if len(groups) == 1:
        return [faces]
    return [torch.as_tensor(triangles[indices], device=faces.device) for indices in groups.values()]

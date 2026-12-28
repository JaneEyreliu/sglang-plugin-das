import torch
import torch.nn.functional as F


def remap_draft_routes(ids, weights, local_experts, comm_experts, comm_topk):
    if ids.shape != weights.shape or ids.size(1) != 3 or comm_topk != 6:
        raise ValueError("Expected DSpark top-3 routes and a top-6 communication layout")
    padding = (0, comm_topk - ids.size(1))
    offset = (ids // local_experts) * (comm_experts - local_experts)
    mapped = torch.where(ids >= 0, ids + offset, -1)
    return F.pad(mapped, padding, value=-1), F.pad(weights, padding)

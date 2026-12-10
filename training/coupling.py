import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import logsumexp


def ot_plan(source, target, *, method="exact", reg=1.0):
    source_rows = source.detach().flatten(1).cpu().double().numpy()
    target_rows = target.detach().flatten(1).cpu().double().numpy()
    cost = cdist(source_rows, target_rows, metric="sqeuclidean")
    mass = 1 / len(source)

    if method == "exact":
        rows, columns = linear_sum_assignment(cost)
        plan = torch.zeros(cost.shape, dtype=torch.float64)
        plan[rows, columns] = mass
        return plan

    log_plan = -cost / reg
    log_mass = np.log(mass)
    for _ in range(100):
        log_plan += log_mass - logsumexp(log_plan, axis=1, keepdims=True)
        log_plan += log_mass - logsumexp(log_plan, axis=0, keepdims=True)

    return torch.from_numpy(np.exp(log_plan))

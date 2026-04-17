import numpy as np

def crowding_distance(F, front):
    """
    Calcula crowding distance para un frente.
    """
    m = F.shape[1]
    distances = {i: 0 for i in front}

    for j in range(m):
        sorted_front = sorted(front, key=lambda i: F[i][j])
        distances[sorted_front[0]] = float("inf")
        distances[sorted_front[-1]] = float("inf")

        f_min = F[sorted_front[0]][j]
        f_max = F[sorted_front[-1]][j]

        if f_max - f_min == 0:
            continue

        for k in range(1, len(sorted_front) - 1):
            prev = F[sorted_front[k - 1]][j]
            next_ = F[sorted_front[k + 1]][j]
            distances[sorted_front[k]] += (next_ - prev) / (f_max - f_min)

    return distances


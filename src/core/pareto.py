import numpy as np

def dominates(a, b):
    return np.all(a <= b) and np.any(a < b)

def non_dominated_sorting(F):
    """
    Retorna lista de frentes (listas de índices)
    """
    n = len(F)
    S = [[] for _ in range(n)]
    n_dom = [0] * n
    fronts = [[]]

    for p in range(n):
        for q in range(n):
            if dominates(F[p], F[q]):
                S[p].append(q)
            elif dominates(F[q], F[p]):
                n_dom[p] += 1

        if n_dom[p] == 0:
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        next_front = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    next_front.append(q)
        i += 1
        fronts.append(next_front)

    return fronts[:-1]



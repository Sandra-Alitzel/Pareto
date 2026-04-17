def select_population(fronts, crowding_dict, n_select):
    selected = []

    for front in fronts:
        if len(selected) + len(front) <= n_select:
            selected.extend(front)
        else:
            # ordenar por crowding (descendente)
            sorted_front = sorted(
                front, key=lambda i: crowding_dict[i], reverse=True
            )
            remaining = n_select - len(selected)
            selected.extend(sorted_front[:remaining])
            break

    return selected


import sys
from pathlib import Path

# Permite ejecutar el script como módulo
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent))

from loaders.render import load_data
from core.pareto import non_dominated_sorting
from core.crowding import crowding_distance
from core.selection import select_population
from visualization.plot import plot_2d

def main(file_path):
    F = load_data(file_path)

    fronts = non_dominated_sorting(F)

    crowding_dict = {}
    for front in fronts:
        cd = crowding_distance(F, front)
        crowding_dict.update(cd)

    n_select = int(len(F) * 0.5)
    selected = select_population(fronts, crowding_dict, n_select)

    # Tabla
    print("Idx | Front | Crowding | Selected")
    for i in range(len(F)):
        front_id = next(j for j, f in enumerate(fronts) if i in f)
        print(i, front_id + 1, crowding_dict[i], i in selected)

    # Plot si k=2
    if F.shape[1] == 2:
        plot_2d(F, fronts)
    else:
        plot_2d(F, [fronts[0]])

if __name__ == "__main__":
    main("/data/Toy_2_2_15.dat")
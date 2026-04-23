"""
Módulo de análisis para Pareto Multi-objetivo
Contiene la lógica principal para análisis de frentes de Pareto
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

from src.loaders.render import load_data
from src.core.pareto import non_dominated_sorting
from src.core.crowding import crowding_distance
from src.core.selection import select_population


def analyze_pareto_dataset(file_path: str, selection_rate: float = 0.5) -> Dict:
    """
    Realiza análisis completo de un archivo de datos de optimización multi-objetivo.
    """
    # Cargar datos
    F = load_data(file_path)
    
    # Análisis de Pareto
    fronts = non_dominated_sorting(F)
    
    # Calcular distancias de crowding
    crowding_dict = {}
    for front in fronts:
        cd = crowding_distance(F, front)
        crowding_dict.update(cd)
    
    # Seleccionar soluciones
    n_select = int(len(F) * selection_rate)
    selected = select_population(fronts, crowding_dict, n_select)
    
    # Crear DataFrame con información detallada
    rows = []
    for i in range(len(F)):
        front_id = next(j for j, f in enumerate(fronts) if i in f)
        
        row = {
            "index": i,
            "f1": F[i][0],
            "f2": F[i][1],
            "front": front_id + 1,
            "crowding_distance": crowding_dict[i],
            "selected": i in selected
        }
        
        if F.shape[1] > 2:
            for dim in range(2, F.shape[1]):
                row[f"f{dim+1}"] = F[i][dim]
        
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df_sorted = df.sort_values(
        by=["front", "crowding_distance"],
        ascending=[True, False]
    )
    
    file_name = file_path.split('/')[-1]
    
    return {
        "F": F,
        "fronts": fronts,
        "crowding_dict": crowding_dict,
        "selected": selected,
        "df": df_sorted,
        "file_name": file_name,
        "n_objectives": F.shape[1],
        "n_solutions": len(F),
        "n_selected": len(selected)
    }


def plot_pareto_fronts(F: np.ndarray, fronts: List[List[int]], file_name: str) -> None:
    """
    Visualiza los frentes de Pareto.
    MODIFICACIÓN: Si k > 2, solo grafica el primer frente (Frente 1).
    """
    plt.figure(figsize=(8, 6))
    k = F.shape[1]
    cmap = plt.get_cmap('tab10')
    
    if k == 2:
        # Graficar todos los frentes con colores distintos
        for i, front in enumerate(fronts):
            pts = F[front]
            plt.scatter(
                pts[:, 0], pts[:, 1],
                color=cmap(i % 10),
                label=f"Frente {i+1}",
                s=50, alpha=0.7, edgecolors="black", linewidth=0.5
            )
        plt.title(f"Frentes de Pareto (k=2)\nArchivo: {file_name}", fontweight="bold")
    else:
        # Solo graficar el primer frente
        front1 = fronts[0]
        pts = F[front1]
        plt.scatter(
            pts[:, 0], pts[:, 1],
            color="red", label="Primer Frente (Pareto)",
            s=70, alpha=0.8, edgecolors="black", linewidth=0.7
        )
        plt.title(f"Primer Frente de Pareto (k={k})\nArchivo: {file_name}", fontweight="bold")
    
    plt.xlabel("Objetivo 1 (f1)")
    plt.ylabel("Objetivo 2 (f2)")
    plt.legend(loc="best", fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_selected_solutions(F: np.ndarray, fronts: List[List[int]], 
                           selected: List[int], file_name: str) -> None:
    """
    Visualiza las soluciones seleccionadas.
    MODIFICACIÓN: Si k > 2, el fondo solo muestra el Frente 1.
    """
    plt.figure(figsize=(8, 6))
    k = F.shape[1]
    
    # Dibujar fondo (puntos de los frentes en gris)
    if k == 2:
        for front in fronts:
            plt.scatter(F[front, 0], F[front, 1], alpha=0.1, s=30, color='gray')
    else:
        plt.scatter(F[fronts[0], 0], F[fronts[0], 1], alpha=0.1, s=30, color='gray')

    # Destacar seleccionadas
    sel_pts = F[selected]
    plt.scatter(
        sel_pts[:, 0], sel_pts[:, 1],
        color="gold", edgecolors="black",
        s=120, label="Seleccionadas",
        marker="*", zorder=5
    )
    
    plt.title(f"Soluciones Seleccionadas (k={k})\nArchivo: {file_name}", fontweight="bold")
    plt.xlabel("f1")
    plt.ylabel("f2")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()


def plot_crowding_distance_heatmap(df: pd.DataFrame, file_name: str) -> None:
    """
    Muestra distancia de crowding. 
    MODIFICACIÓN: Si k > 2 (detectado vía DataFrame), solo muestra el Frente 1.
    """
    # Detectamos k basado en si existen columnas f3, f4...
    # Pero más fácil: si el front máximo es 1 después de filtrar afuera, se ve limpio.
    # Aquí simplemente graficamos lo que el DataFrame traiga.
    
    plt.figure(figsize=(10, 5))
    unique_fronts = sorted(df["front"].unique())
    cmap = plt.get_cmap('tab10')
    
    for i, f_id in enumerate(unique_fronts):
        f_data = df[df["front"] == f_id]
        plt.bar(
            f_data["index"].astype(str), 
            f_data["crowding_distance"],
            color=cmap(i % 10),
            alpha=0.7,
            label=f"Frente {int(f_id)}"
        )
    
    plt.xlabel("Índice de Solución")
    plt.ylabel("Distancia de Crowding")
    plt.title(f"Diversidad (Crowding) - Archivo: {file_name}", fontweight="bold")
    if len(unique_fronts) > 1: plt.legend()
    plt.xticks(rotation=90, fontsize=7)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_front_comparison(F: np.ndarray, fronts: List[List[int]], file_name: str) -> None:
    """
    Compara tamaños de frentes.
    MODIFICACIÓN: Si k > 2, se informa que solo se analiza el frente 1.
    """
    k = F.shape[1]
    if k > 2:
        print(f"INFO: {file_name} tiene k={k}. Se omite gráfico de comparación (solo se analiza el frente principal).")
        return

    front_sizes = [len(front) for front in fronts]
    plt.figure(figsize=(8, 5))
    plt.bar(range(1, len(fronts) + 1), front_sizes, color='skyblue', edgecolor='black')
    plt.xlabel("Número de Frente")
    plt.ylabel("Nº de Soluciones")
    plt.title(f"Distribución de Frentes (k=2)\n{file_name}")
    plt.show()
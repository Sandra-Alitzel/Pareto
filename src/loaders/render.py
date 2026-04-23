import numpy as np

def load_data(file_path: str) -> np.ndarray:
    return np.loadtxt(file_path)


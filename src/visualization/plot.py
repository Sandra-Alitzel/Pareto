import matplotlib.pyplot as plt

def plot_2d(F, fronts):
    colors = ["red", "blue", "green", "purple", "orange"]

    for i, front in enumerate(fronts):
        pts = F[front]
        plt.scatter(pts[:, 0], pts[:, 1], color=colors[i % len(colors)], label=f"Front {i+1}")

    plt.xlabel("f1")
    plt.ylabel("f2")
    plt.legend()
    plt.show()



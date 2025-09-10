%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
from IPython.display import HTML

# --- Generate synthetic data ---
np.random.seed(42)
X = np.linspace(0, 10, 50)
y = 2 * X + 1 + np.random.randn(50)

# --- Hyperparameters ---
learning_rate = 0.001
iterations = 100

# --- Error function (MSE) ---
def mse(m, c):
    y_pred = m * X + c
    return np.mean((y - y_pred) ** 2)

# --- Gradient Descent to collect history ---
m, c = 0, 0
history = []

for _ in range(iterations):
    y_pred = m * X + c
    error = mse(m, c)
    history.append((m, c, error))
    dm = -2 * np.mean(X * (y - y_pred))
    dc = -2 * np.mean(y - y_pred)
    m -= learning_rate * dm
    c -= learning_rate * dc

history = np.array(history)

# --- 3D error surface data ---
m_vals = np.linspace(0, 4, 50)
c_vals = np.linspace(-2, 4, 50)
M, C = np.meshgrid(m_vals, c_vals)
Z = np.zeros_like(M)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        Z[i, j] = mse(M[i, j], C[i, j])

# --- Setup combined figure ---
fig = plt.figure(figsize=(18, 5))

# === Subplot 1: Line fitting ===
ax1 = fig.add_subplot(1, 3, 1)
ax1.scatter(X, y, color="blue", label="Data")
line, = ax1.plot([], [], 'r-', linewidth=2, label="Fitted Line")
ax1.set_xlim(0, 10)
ax1.set_ylim(min(y) - 2, max(y) + 2)
ax1.set_title("Line Fitting")
ax1.legend()

# === Subplot 2: Error plot ===
ax2 = fig.add_subplot(1, 3, 2)
error_line, = ax2.plot([], [], 'g-', linewidth=2)
ax2.set_xlim(0, iterations)
ax2.set_ylim(0, max(history[:, 2]))
ax2.set_title("Error Reduction")
ax2.set_xlabel("Iteration")
ax2.set_ylabel("MSE")

# === Subplot 3: 3D Error Surface ===
ax3 = fig.add_subplot(1, 3, 3, projection="3d")
ax3.plot_surface(M, C, Z, cmap="viridis", alpha=0.6)
point, = ax3.plot([], [], [], 'ro', markersize=5)
path_line, = ax3.plot([], [], [], 'r-', linewidth=2, label="Descent Path")
ax3.set_xlabel("Slope (m)")
ax3.set_ylabel("Intercept (c)")
ax3.set_zlabel("Error (MSE)")
ax3.set_title("3D Gradient Descent")
ax3.view_init(elev=30, azim=120)
ax3.legend()

# === Update function for all three animations ===
def update(frame):
    m, c, error = history[frame]

    # Update line fitting
    y_pred = m * X + c
    line.set_data(X, y_pred)

    # Update error line
    error_line.set_data(range(frame+1), history[:frame+1, 2])

    # Update 3D point and path
    path_line.set_data(history[:frame+1, 0], history[:frame+1, 1])
    path_line.set_3d_properties(history[:frame+1, 2])
    point.set_data(m, c)
    point.set_3d_properties(error)

    return line, error_line, path_line, point

# === Create animation ===
ani = FuncAnimation(fig, update, frames=iterations, interval=100, blit=False)

# === Show in notebook ===
HTML(ani.to_jshtml())

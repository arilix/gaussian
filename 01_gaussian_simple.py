"""Contoh Gaussian paling simpel: 1D dan 2D."""
import numpy as np
import matplotlib.pyplot as plt


# ---------- 1D ----------
def gaussian_1d(x, mu, sigma):
    return np.exp(-((x - mu) ** 2) / (2 * sigma**2))


# ---------- 2D ----------
def gaussian_2d(X, Y, mu, cov):
    """mu: pusat (2,), cov: matriks kovarians 2x2."""
    pos = np.stack([X - mu[0], Y - mu[1]], axis=-1)  # (H, W, 2)
    inv = np.linalg.inv(cov)
    # d^T * inv(cov) * d  untuk setiap piksel
    m = np.einsum("...i,ij,...j->...", pos, inv, pos)
    return np.exp(-0.5 * m)


fig, axes = plt.subplots(1, 4, figsize=(16, 4))

# 1D: pengaruh sigma
x = np.linspace(-5, 5, 400)
for sigma in (0.5, 1.0, 2.0):
    axes[0].plot(x, gaussian_1d(x, 0, sigma), label=f"sigma={sigma}")
axes[0].set_title("1D: sigma = lebar lonceng")
axes[0].legend()

# 2D grid
lin = np.linspace(-5, 5, 200)
X, Y = np.meshgrid(lin, lin)

# 2D bulat: kovarians diagonal sama
axes[1].imshow(gaussian_2d(X, Y, [0, 0], np.array([[1, 0], [0, 1]])),
               extent=(-5, 5, -5, 5), cmap="magma")
axes[1].set_title("2D bulat")

# 2D lonjong: x lebar, y sempit
axes[2].imshow(gaussian_2d(X, Y, [0, 0], np.array([[4, 0], [0, 0.5]])),
               extent=(-5, 5, -5, 5), cmap="magma")
axes[2].set_title("2D lonjong")

# 2D miring: ada nilai off-diagonal (rotasi)
axes[3].imshow(gaussian_2d(X, Y, [0, 0], np.array([[2, 1.5], [1.5, 2]])),
               extent=(-5, 5, -5, 5), cmap="magma")
axes[3].set_title("2D miring")

plt.tight_layout()
plt.savefig("01_gaussian_simple.png", dpi=100)
print("Tersimpan: 01_gaussian_simple.png")

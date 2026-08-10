import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
 
def divided_diff(x, y):
    """
    Compute the Newton divided difference coefficients.
    x, y : lists or arrays of data points
    returns: array of coefficients [f[x0], f[x0,x1], f[x0,x1,x2], ...]
    """
    n = len(x)
    coef = np.zeros([n, n])
    coef[:, 0] = y  # 0th column = y values
 
    for j in range(1, n):
        for i in range(n - j):
            coef[i][j] = (coef[i+1][j-1] - coef[i][j-1]) / (x[i+j] - x[i])
 
    # first row holds f[x0], f[x0,x1], f[x0,x1,x2], ...
    return coef[0, :]
 
def newton_poly(coef, x_data, x):
    """
    Evaluate the Newton divided-difference polynomial at point(s) x.
    coef   : coefficients from divided_diff
    x_data : original x data points
    x      : scalar or array, point(s) to evaluate
    """
    n = len(coef) - 1
    p = coef[n]
    for k in range(1, n + 1):
        p = coef[n-k] + (x - x_data[n-k]) * p
    return p
 
# ---- test data ----
x_data = np.array([0, 1, 2, 3, 4, 5, 6], dtype=float)
y_data = np.array([1, 3, 7, 13, 21, 31, 43], dtype=float)
 
coef = divided_diff(x_data, y_data)
print("Divided difference coefficients (top row of table):")
print(coef)
 
f_35 = newton_poly(coef, x_data, 3.5)
print(f"\nf(3.5) approx = {f_35}")
 
# dense x for smooth curve
x_dense = np.linspace(0, 6, 300)
y_dense = newton_poly(coef, x_data, x_dense)
 
plt.figure(figsize=(7,5))
plt.plot(x_dense, y_dense, label="Newton's Divided Difference P(x)", color="#2563eb", linewidth=2)
plt.scatter(x_data, y_data, color="#dc2626", zorder=5, label="Data points")
plt.scatter([3.5], [f_35], color="#16a34a", zorder=6, s=80, marker="D", label=f"f(3.5) ≈ {f_35:.2f}")
plt.title("Newton's Divided Difference Interpolation")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("interpolation_plot.png", dpi=150)
print("\nPlot saved.")
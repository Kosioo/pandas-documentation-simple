import numpy as np

# 1. Creating arrays
a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
b = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
zeros = np.zeros(5)
ones = np.ones(5)
grid = np.linspace(0, 10, 5)       # 5 evenly spaced points from 0 to 10 (great for plotting)
seq = np.arange(0, 10, 2)          # [0, 2, 4, 6, 8]
print("grid:", grid, "| seq:", seq)

# 2. Element-wise math (no loops needed)
print("a + b:", a + b)
print("a ** 2:", a ** 2)
print("sqrt:", np.round(np.sqrt(a), 3))
print("log:", np.round(np.log(a), 3))
print("log1p (safe for 0s):", np.round(np.log1p(np.array([0, 1, 2])), 3))
print("abs:", np.abs(np.array([-3, 2, -5])))

# 3. Fast vectorized if/else with np.where
tags = np.where(a > 3, "high", "low")
clipped_flags = np.where(a >= 3, 1, 0)
print("tags:", tags, "| flags:", clipped_flags)

# 4. Clipping outliers to a range
raw = np.array([-100.0, 1.0, 2.0, 3.0, 500.0])
print("clipped:", np.clip(raw, 0, 10))

# 5. Basic stats & percentiles
vals = np.array([12, 15, 14, 10, 18, 20, 100])
print("mean:", np.mean(vals), "| median:", np.median(vals), "| std:", np.std(vals, ddof=1))
print("10th / 50th / 90th pct:", np.percentile(vals, [10, 50, 90]))
print("argmax / argmin:", np.argmax(vals), np.argmin(vals))  # index of max / min

# 6. Handling NaNs in numpy arrays (use nan-safe versions)
with_nan = np.array([1.0, 2.0, np.nan, 4.0])
print("nanmean:", np.nanmean(with_nan), "| nan count:", np.isnan(with_nan).sum())

# 7. Quick correlation & dot product
x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 5, 4, 5])
print("corr:", np.round(np.corrcoef(x, y)[0, 1], 4))
print("dot product:", x @ y)

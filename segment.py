import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Synthetic customer data: annual spend and visit frequency.
X = np.array([[12, 2], [15, 3], [18, 2], [70, 12], [75, 14],
              [80, 13], [35, 7], [40, 8], [38, 6]], dtype=float)
scaled = StandardScaler().fit_transform(X)
model = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = model.fit_predict(scaled)
for row, label in zip(X, labels):
    print(f"Spend={row[0]:.0f}, visits={row[1]:.0f} -> segment {label}")

import pandas as pd
import numpy as np
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import seaborn as sns

# Extract coordinates for distance calculation
coords = ev_zones[['x_coordinate', 'y_coordinate']].values

# Compute pairwise Euclidean distance matrix
# Using scipy's cdist for efficient computation
distance_matrix_array = cdist(coords, coords, metric='euclidean')

# Create DataFrame with zone IDs as both row and column labels
distance_matrix = pd.DataFrame(
    distance_matrix_array,
    index=ev_zones['zone_id'],
    columns=ev_zones['zone_id']
)

# Display statistics about the distance matrix
print("Euclidean Distance Matrix Statistics")
print("=" * 60)
print(f"\nMatrix shape: {distance_matrix.shape}")
print(f"Number of zone pairs: {distance_matrix.size}")
print(f"\nDistance range: {distance_matrix.values[distance_matrix.values > 0].min():.2f} - {distance_matrix.values.max():.2f} units")
print(f"Average distance between zones: {distance_matrix.values[distance_matrix.values > 0].mean():.2f} units")
print(f"Median distance: {np.median(distance_matrix.values[distance_matrix.values > 0]):.2f} units")

print(f"\n{'=' * 60}")
print("\nDistance matrix preview (first 5x5 zones):")
print(distance_matrix.iloc[:5, :5].round(2))

# Create heatmap visualization
plt.style.use('dark_background')

# Set Zerve design system colors
bg_color = '#1D1D20'
primary_text = '#fbfbff'
secondary_text = '#909094'

# Create figure with appropriate size for 25x25 matrix
fig, ax = plt.subplots(figsize=(14, 12))
fig.patch.set_facecolor(bg_color)
ax.set_facecolor(bg_color)

# Create heatmap with custom colormap for better visualization
# Using 'viridis' reversed for dark background compatibility
heatmap = ax.imshow(
    distance_matrix.values,
    cmap='plasma',
    aspect='auto',
    interpolation='nearest'
)

# Add colorbar
cbar = plt.colorbar(heatmap, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label('Euclidean Distance', fontsize=12, color=primary_text, fontweight='bold')
cbar.ax.tick_params(colors=primary_text, labelsize=10)
cbar.outline.set_edgecolor(secondary_text)

# Set tick labels for both axes
ax.set_xticks(range(len(distance_matrix)))
ax.set_yticks(range(len(distance_matrix)))
ax.set_xticklabels(distance_matrix.columns, rotation=90, fontsize=8, color=primary_text)
ax.set_yticklabels(distance_matrix.index, fontsize=8, color=primary_text)

# Add labels and title
ax.set_xlabel('Zone ID', fontsize=12, color=primary_text, fontweight='bold', labelpad=10)
ax.set_ylabel('Zone ID', fontsize=12, color=primary_text, fontweight='bold', labelpad=10)
ax.set_title('Pairwise Euclidean Distance Matrix Between EV Charging Zones', 
             fontsize=14, color=primary_text, fontweight='bold', pad=20)

# Style the axes
ax.tick_params(colors=primary_text, labelsize=8)
for spine in ax.spines.values():
    spine.set_edgecolor(secondary_text)

# Add subtle gridlines at zone boundaries
ax.set_xticks(np.arange(len(distance_matrix)) - 0.5, minor=True)
ax.set_yticks(np.arange(len(distance_matrix)) - 0.5, minor=True)
ax.grid(which='minor', color=secondary_text, linestyle='-', linewidth=0.5, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"\n{'=' * 60}")
print("Distance matrix computation complete!")
print(f"The heatmap shows distance patterns - darker colors indicate closer zones")

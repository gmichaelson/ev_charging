import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Set random seed for reproducibility
np.random.seed(42)

# Generate 25 zones with synthetic data
n_zones = 25

# Generate coordinates for zones (simulate a city grid layout)
# x and y coordinates ranging from 0 to 100 to represent a city area
zone_ids = [f"Zone_{i+1:02d}" for i in range(n_zones)]
x_coords = np.random.uniform(0, 100, n_zones)
y_coords = np.random.uniform(0, 100, n_zones)

# Generate demand weights (representing charging demand intensity)
# Using a mix of distributions to create realistic demand patterns
# Some zones will have high demand (commercial/downtown), others low (residential/suburban)
base_demand = np.random.exponential(scale=2.0, size=n_zones)
demand_weights = np.clip(base_demand, 0.1, 10.0)  # Clip to reasonable range
demand_weights = np.round(demand_weights, 2)

# Create the dataset
ev_zones = pd.DataFrame({
    'zone_id': zone_ids,
    'x_coordinate': np.round(x_coords, 2),
    'y_coordinate': np.round(y_coords, 2),
    'demand_weight': demand_weights
})

# Display the dataset
print("EV Charging Zones Dataset")
print("=" * 60)
print(f"\nTotal zones: {len(ev_zones)}")
print(f"\nDemand weight range: {ev_zones['demand_weight'].min():.2f} - {ev_zones['demand_weight'].max():.2f}")
print(f"Average demand: {ev_zones['demand_weight'].mean():.2f}")
print(f"\nDataset preview:\n")
print(ev_zones.head(10))
print("\n...")
print(ev_zones.tail(5))

# Create scatter plot visualization
plt.figure(figsize=(12, 8))
plt.style.use('dark_background')

# Set Zerve design system colors
bg_color = '#1D1D20'
primary_text = '#fbfbff'
secondary_text = '#909094'
accent_color = '#A1C9F4'
highlight_color = '#ffd400'

# Set background
fig = plt.gcf()
fig.patch.set_facecolor(bg_color)
ax = plt.gca()
ax.set_facecolor(bg_color)

# Create scatter plot with point sizes proportional to demand weight
# Scale sizes for better visualization (multiply by factor for visibility)
sizes = ev_zones['demand_weight'] * 100

scatter = plt.scatter(
    ev_zones['x_coordinate'], 
    ev_zones['y_coordinate'], 
    s=sizes,
    c=ev_zones['demand_weight'],
    cmap='YlOrRd',
    alpha=0.7,
    edgecolors=primary_text,
    linewidths=1.5
)

# Add colorbar to show demand intensity
cbar = plt.colorbar(scatter, label='Demand Weight')
cbar.ax.yaxis.label.set_color(primary_text)
cbar.ax.tick_params(colors=primary_text)
cbar.outline.set_edgecolor(secondary_text)

# Customize plot
plt.xlabel('X Coordinate', fontsize=12, color=primary_text, fontweight='bold')
plt.ylabel('Y Coordinate', fontsize=12, color=primary_text, fontweight='bold')
plt.title('EV Charging Zone Demand Distribution', 
          fontsize=16, color=primary_text, fontweight='bold', pad=20)

# Style the axes
ax.tick_params(colors=primary_text, labelsize=10)
ax.spines['bottom'].set_color(secondary_text)
ax.spines['top'].set_color(secondary_text)
ax.spines['left'].set_color(secondary_text)
ax.spines['right'].set_color(secondary_text)

# Add grid for better readability
plt.grid(True, alpha=0.2, color=secondary_text, linestyle='--', linewidth=0.5)

plt.tight_layout()
plt.show()

print(f"\n{'=' * 60}")
print("Visualization complete!")
print(f"Each point represents a zone - larger points indicate higher demand weight")
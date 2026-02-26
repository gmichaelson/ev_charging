import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# Create comparison visualization between random and optimized placement
# Random: random_indices, random_objective, random_zone_ids
# Optimized (unconstrained k-medoids): best_medoids, best_objective, optimal_zone_ids

# Calculate assignments and metrics for both solutions
def get_assignments_and_metrics(medoid_indices, distance_matrix, weights):
    """Calculate cluster assignments and key metrics for a solution."""
    distances_to_medoids = distance_matrix[:, medoid_indices]
    assignments = np.argmin(distances_to_medoids, axis=1)
    min_distances = np.min(distances_to_medoids, axis=1)
    
    # Weighted total distance
    total_weighted_dist = np.sum(weights * min_distances)
    
    # Max distance to nearest station
    max_distance = np.max(min_distances)
    
    # Count zones outside service radius R
    violations = np.sum(min_distances > R)
    
    return assignments, min_distances, total_weighted_dist, max_distance, violations

# Get metrics for random placement
random_assignments, random_min_dist, random_total_dist, random_max_dist, random_violations = \
    get_assignments_and_metrics(random_indices, distance_matrix_array, demand_weights)

# Get metrics for optimized placement
optimal_assignments, optimal_min_dist, optimal_total_dist, optimal_max_dist, optimal_violations = \
    get_assignments_and_metrics(best_medoids, distance_matrix_array, demand_weights)

print("=" * 80)
print("COMPARISON: RANDOM vs OPTIMIZED PLACEMENT")
print("=" * 80)
print()
print(f"Random Placement:")
print(f"  Stations: {random_zone_ids}")
print(f"  Total weighted distance: {random_total_dist:.2f}")
print(f"  Max distance to nearest station: {random_max_dist:.2f}")
print(f"  Zones outside service radius (R={R}): {random_violations}")
print()
print(f"Optimized Placement (K-Medoids):")
print(f"  Stations: {optimal_zone_ids}")
print(f"  Total weighted distance: {optimal_total_dist:.2f}")
print(f"  Max distance to nearest station: {optimal_max_dist:.2f}")
print(f"  Zones outside service radius (R={R}): {optimal_violations}")
print()
print(f"Improvement:")
print(f"  Distance reduction: {random_total_dist - optimal_total_dist:.2f} ({(1 - optimal_total_dist/random_total_dist)*100:.1f}%)")
print(f"  Max distance reduction: {random_max_dist - optimal_max_dist:.2f}")
print(f"  Violation reduction: {random_violations - optimal_violations} zones")
print()

# Create side-by-side comparison plot
fig_comparison = plt.figure(figsize=(18, 8))

# Zerve design system colors
bg_col = '#1D1D20'
primary_txt = '#fbfbff'
secondary_txt = '#909094'
cluster_palette = ['#A1C9F4', '#FFB482', '#8DE5A1']  # Light blue, orange, green
station_color = '#ffd400'  # Highlight yellow
violation_color = '#f04438'  # Warning red
radius_color = '#17b26a'  # Success green

fig_comparison.patch.set_facecolor(bg_col)

# LEFT PANEL: Random placement
ax_left = plt.subplot(1, 2, 1)
ax_left.set_facecolor(bg_col)

# Plot zones colored by cluster assignment
for cluster_i in range(k):
    cluster_mask = random_assignments == cluster_i
    # Check for violations in this cluster
    violation_mask = cluster_mask & (random_min_dist > R)
    feasible_mask = cluster_mask & (random_min_dist <= R)
    
    # Plot feasible zones in cluster color
    if np.any(feasible_mask):
        ax_left.scatter(x_coords[feasible_mask], y_coords[feasible_mask],
                       c=cluster_palette[cluster_i], s=200, alpha=0.6,
                       edgecolors=primary_txt, linewidths=1.5, zorder=2)
    
    # Plot violation zones in red
    if np.any(violation_mask):
        ax_left.scatter(x_coords[violation_mask], y_coords[violation_mask],
                       c=violation_color, s=200, alpha=0.8,
                       edgecolors=primary_txt, linewidths=2, zorder=3,
                       marker='s')  # Square marker for violations

# Plot service radius circles
for station_i in random_indices:
    circle = Circle((x_coords[station_i], y_coords[station_i]), R,
                   fill=False, edgecolor=radius_color, linewidth=2, 
                   linestyle='--', alpha=0.4, zorder=1)
    ax_left.add_patch(circle)

# Plot station locations
ax_left.scatter(x_coords[random_indices], y_coords[random_indices],
               c=station_color, s=600, marker='*', 
               edgecolors=primary_txt, linewidths=2, zorder=4,
               label='Charging Stations')

# Add zone labels
for zone_i in range(n_zones):
    ax_left.text(x_coords[zone_i], y_coords[zone_i], zone_ids[zone_i],
                ha='center', va='center', fontsize=7, 
                color=bg_col, fontweight='bold', zorder=5)

ax_left.set_xlabel('X Coordinate', fontsize=12, color=primary_txt, fontweight='bold')
ax_left.set_ylabel('Y Coordinate', fontsize=12, color=primary_txt, fontweight='bold')
ax_left.set_title('Random Placement', fontsize=16, color=primary_txt, 
                 fontweight='bold', pad=20)
ax_left.tick_params(colors=secondary_txt, labelsize=10)
ax_left.grid(True, alpha=0.15, color=secondary_txt, linestyle=':')

# Add metrics text box
metrics_text_random = (
    f'Total Weighted Distance: {random_total_dist:.1f}\n'
    f'Max Distance: {random_max_dist:.1f}\n'
    f'Constraint Violations: {random_violations}'
)
ax_left.text(0.02, 0.98, metrics_text_random,
            transform=ax_left.transAxes, fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor=bg_col, alpha=0.8, 
                     edgecolor=secondary_txt, linewidth=1.5),
            color=primary_txt, fontfamily='monospace')

for spine in ax_left.spines.values():
    spine.set_edgecolor(secondary_txt)
    spine.set_linewidth(1)

# RIGHT PANEL: Optimized placement
ax_right = plt.subplot(1, 2, 2)
ax_right.set_facecolor(bg_col)

# Plot zones colored by cluster assignment
for cluster_i in range(k):
    cluster_mask = optimal_assignments == cluster_i
    # Check for violations in this cluster
    violation_mask = cluster_mask & (optimal_min_dist > R)
    feasible_mask = cluster_mask & (optimal_min_dist <= R)
    
    # Plot feasible zones in cluster color
    if np.any(feasible_mask):
        ax_right.scatter(x_coords[feasible_mask], y_coords[feasible_mask],
                        c=cluster_palette[cluster_i], s=200, alpha=0.6,
                        edgecolors=primary_txt, linewidths=1.5, zorder=2)
    
    # Plot violation zones in red
    if np.any(violation_mask):
        ax_right.scatter(x_coords[violation_mask], y_coords[violation_mask],
                        c=violation_color, s=200, alpha=0.8,
                        edgecolors=primary_txt, linewidths=2, zorder=3,
                        marker='s')

# Plot service radius circles
for station_i in best_medoids:
    circle = Circle((x_coords[station_i], y_coords[station_i]), R,
                   fill=False, edgecolor=radius_color, linewidth=2, 
                   linestyle='--', alpha=0.4, zorder=1)
    ax_right.add_patch(circle)

# Plot station locations
ax_right.scatter(x_coords[best_medoids], y_coords[best_medoids],
                c=station_color, s=600, marker='*', 
                edgecolors=primary_txt, linewidths=2, zorder=4,
                label='Charging Stations')

# Add zone labels
for zone_i in range(n_zones):
    ax_right.text(x_coords[zone_i], y_coords[zone_i], zone_ids[zone_i],
                 ha='center', va='center', fontsize=7, 
                 color=bg_col, fontweight='bold', zorder=5)

ax_right.set_xlabel('X Coordinate', fontsize=12, color=primary_txt, fontweight='bold')
ax_right.set_ylabel('Y Coordinate', fontsize=12, color=primary_txt, fontweight='bold')
ax_right.set_title('Optimized Placement (K-Medoids)', fontsize=16, color=primary_txt, 
                  fontweight='bold', pad=20)
ax_right.tick_params(colors=secondary_txt, labelsize=10)
ax_right.grid(True, alpha=0.15, color=secondary_txt, linestyle=':')

# Add metrics text box
metrics_text_optimal = (
    f'Total Weighted Distance: {optimal_total_dist:.1f}\n'
    f'Max Distance: {optimal_max_dist:.1f}\n'
    f'Constraint Violations: {optimal_violations}'
)
ax_right.text(0.02, 0.98, metrics_text_optimal,
             transform=ax_right.transAxes, fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor=bg_col, alpha=0.8, 
                      edgecolor=secondary_txt, linewidth=1.5),
             color=primary_txt, fontfamily='monospace')

for spine in ax_right.spines.values():
    spine.set_edgecolor(secondary_txt)
    spine.set_linewidth(1)

plt.tight_layout()
plt.show()

print("✓ Comparison visualization created successfully")

import numpy as np
import matplotlib.pyplot as plt

# Zerve design system colors
bg_color = '#1D1D20'
primary_text = '#fbfbff'
secondary_text = '#909094'
accent_blue = '#A1C9F4'
accent_orange = '#FFB482'
accent_green = '#8DE5A1'
accent_coral = '#FF9F9B'
highlight_color = '#ffd400'
success_green = '#17b26a'

# Create comprehensive visualization
fig = plt.figure(figsize=(16, 12))
fig.patch.set_facecolor(bg_color)

# Layout: 2x2 grid
gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.25)

# ============================================================================
# 1. Optimal Station Placement Map
# ============================================================================
ax1 = fig.add_subplot(gs[0, :])
ax1.set_facecolor(bg_color)

# Calculate assignments for visualization
distances_to_medoids = distance_matrix_array[:, kmedoids_medoid_indices]
cluster_assignments = np.argmin(distances_to_medoids, axis=1)

# Define cluster colors
cluster_colors = [accent_blue, accent_orange, accent_green]

# Plot each cluster
for cluster_idx in range(k):
    cluster_mask = cluster_assignments == cluster_idx
    cluster_zones = np.where(cluster_mask)[0]
    
    # Plot zones in this cluster
    ax1.scatter(
        x_coords[cluster_zones],
        y_coords[cluster_zones],
        s=demand_weights[cluster_zones] * 100,
        c=[cluster_colors[cluster_idx]],
        alpha=0.5,
        edgecolors=primary_text,
        linewidth=0.5,
        label=f'Cluster {cluster_idx + 1}'
    )

# Highlight the medoid stations
ax1.scatter(
    x_coords[kmedoids_medoid_indices],
    y_coords[kmedoids_medoid_indices],
    s=800,
    c=highlight_color,
    marker='*',
    edgecolors=primary_text,
    linewidth=2,
    label='Charging Stations',
    zorder=10
)

# Add station labels
for i, idx in enumerate(kmedoids_medoid_indices):
    ax1.annotate(
        kmedoids_zone_ids[i],
        (x_coords[idx], y_coords[idx]),
        xytext=(0, 15),
        textcoords='offset points',
        ha='center',
        fontsize=10,
        fontweight='bold',
        color=highlight_color,
        bbox=dict(boxstyle='round,pad=0.3', facecolor=bg_color, edgecolor=highlight_color, linewidth=1.5)
    )

ax1.set_xlabel('X Coordinate', fontsize=12, color=primary_text, fontweight='bold')
ax1.set_ylabel('Y Coordinate', fontsize=12, color=primary_text, fontweight='bold')
ax1.set_title(
    'Optimal Charging Station Placement (K-Medoids, k=3)\nZone sizes reflect demand weights',
    fontsize=14,
    color=primary_text,
    fontweight='bold',
    pad=15
)
ax1.tick_params(colors=primary_text, labelsize=10)
ax1.grid(True, alpha=0.15, color=secondary_text, linestyle='--', linewidth=0.5)
ax1.legend(loc='upper right', framealpha=0.9, facecolor=bg_color, edgecolor=secondary_text, 
           fontsize=10, labelcolor=primary_text)

for spine in ax1.spines.values():
    spine.set_edgecolor(secondary_text)
    spine.set_linewidth(1)

# ============================================================================
# 2. Convergence History
# ============================================================================
ax2 = fig.add_subplot(gs[1, 0])
ax2.set_facecolor(bg_color)

# Plot convergence
iterations_range = range(1, len(kmedoids_history) + 1)
ax2.plot(
    iterations_range,
    kmedoids_history,
    marker='o',
    color=accent_blue,
    linewidth=2.5,
    markersize=8,
    markerfacecolor=highlight_color,
    markeredgecolor=primary_text,
    markeredgewidth=1.5
)

# Highlight final value
ax2.axhline(
    y=kmedoids_objective,
    color=success_green,
    linestyle='--',
    linewidth=2,
    alpha=0.7,
    label=f'Final: {kmedoids_objective:.2f}'
)

ax2.set_xlabel('Iteration', fontsize=11, color=primary_text, fontweight='bold')
ax2.set_ylabel('Objective Value', fontsize=11, color=primary_text, fontweight='bold')
ax2.set_title('Algorithm Convergence', fontsize=13, color=primary_text, fontweight='bold', pad=12)
ax2.tick_params(colors=primary_text, labelsize=10)
ax2.grid(True, alpha=0.15, color=secondary_text, linestyle='--', linewidth=0.5)
ax2.legend(loc='upper right', framealpha=0.9, facecolor=bg_color, edgecolor=secondary_text,
           fontsize=10, labelcolor=primary_text)

for spine in ax2.spines.values():
    spine.set_edgecolor(secondary_text)
    spine.set_linewidth(1)

# ============================================================================
# 3. Comparison Bar Chart
# ============================================================================
ax3 = fig.add_subplot(gs[1, 1])
ax3.set_facecolor(bg_color)

# Comparison data
configurations = ['Random\nPlacement', 'K-Medoids\n(k=3)']
objectives = [random_objective, kmedoids_objective]
colors = [accent_coral, success_green]

bars = ax3.bar(configurations, objectives, color=colors, edgecolor=primary_text, linewidth=2, width=0.5)

# Add value labels on bars
for i, (bar, value) in enumerate(zip(bars, objectives)):
    height = bar.get_height()
    ax3.text(
        bar.get_x() + bar.get_width() / 2,
        height + 30,
        f'{value:.2f}',
        ha='center',
        va='bottom',
        fontsize=12,
        fontweight='bold',
        color=primary_text
    )

# Add improvement annotation
improvement_pct = ((random_objective - kmedoids_objective) / random_objective * 100)
ax3.annotate(
    f'{improvement_pct:.1f}% improvement',
    xy=(1, kmedoids_objective),
    xytext=(0.5, (random_objective + kmedoids_objective) / 2),
    fontsize=11,
    fontweight='bold',
    color=highlight_color,
    ha='center',
    arrowprops=dict(arrowstyle='->', color=highlight_color, lw=2)
)

ax3.set_ylabel('Total Weighted Distance', fontsize=11, color=primary_text, fontweight='bold')
ax3.set_title('Performance Comparison', fontsize=13, color=primary_text, fontweight='bold', pad=12)
ax3.tick_params(colors=primary_text, labelsize=10)
ax3.grid(True, axis='y', alpha=0.15, color=secondary_text, linestyle='--', linewidth=0.5)

for spine in ax3.spines.values():
    spine.set_edgecolor(secondary_text)
    spine.set_linewidth(1)

# Add main title
fig.suptitle(
    'K-Medoids Clustering Results for EV Charging Station Optimization',
    fontsize=16,
    color=primary_text,
    fontweight='bold',
    y=0.98
)

plt.tight_layout(rect=[0, 0, 1, 0.97])

print("Visualization created successfully!")
print()
print("=" * 80)
print("FINAL SUMMARY")
print("=" * 80)
print()
print(f"✓ Algorithm converged in {kmedoids_iterations} iterations")
print(f"✓ Optimal k=3 station placement identified")
print(f"✓ Selected zones: {', '.join(kmedoids_zone_ids)}")
print(f"✓ Final objective value: {kmedoids_objective:.4f}")
print(f"✓ Improvement over random placement: {improvement_pct:.2f}%")
print()
print("The k-medoids algorithm successfully minimized the weighted distance objective")
print("by strategically placing charging stations at high-demand zones with good coverage.")

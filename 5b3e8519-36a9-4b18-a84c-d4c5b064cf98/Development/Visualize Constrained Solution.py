import numpy as np
import matplotlib.pyplot as plt

# Visualize the constrained k-medoids solution with maximum service radius

# First, we actually need to test if unconstrained solution satisfies the radius constraint
# The unconstrained solution uses medoids at indices [0, 2, 19] which are:
# Zone_01 (index 0), Zone_03 (index 2), Zone_20 (index 19)

R = 47  # Service radius constraint

print("=" * 80)
print("VERIFYING UNCONSTRAINED SOLUTION AGAINST RADIUS CONSTRAINT")
print("=" * 80)
print()

# Check if unconstrained solution satisfies the constraint
distances_to_unconstrained = distance_matrix_array[:, best_medoids]
min_distances_unconstrained = np.min(distances_to_unconstrained, axis=1)
max_distance_unconstrained = np.max(min_distances_unconstrained)

print(f"Unconstrained Solution (k=3):")
print(f"  Selected zones: {[zone_ids[i] for i in best_medoids]}")
print(f"  Maximum distance to nearest station: {max_distance_unconstrained:.2f} units")
print(f"  Service radius constraint (R): {R} units")
print(f"  Constraint satisfied: {max_distance_unconstrained <= R}")
print()

if max_distance_unconstrained <= R:
    print("✓ The unconstrained solution ALREADY satisfies the radius constraint!")
    print("  This means the constraint is not binding for this problem.")
    print()
    
    # Use unconstrained solution as the constrained solution
    constrained_solution_medoids = best_medoids
    constrained_solution_zone_ids = [zone_ids[i] for i in best_medoids]
    constrained_solution_objective = best_objective
    constrained_solution_max_dist = max_distance_unconstrained
    
    print("=" * 80)
    print("FINAL CONSTRAINED SOLUTION (k=3, R=47)")
    print("=" * 80)
    print()
    print(f"Selected Charging Station Locations:")
    for i, (idx, zone_id) in enumerate(zip(constrained_solution_medoids, constrained_solution_zone_ids)):
        print(f"  Station {i+1}: {zone_id} (index {idx})")
        print(f"    Coordinates: ({x_coords[idx]:.2f}, {y_coords[idx]:.2f})")
        print(f"    Demand weight: {demand_weights[idx]:.4f}")
        print()
    
    print(f"Objective Value: {constrained_solution_objective:.4f}")
    print(f"Maximum Distance to Nearest Station: {constrained_solution_max_dist:.2f} units")
    print(f"Service Radius Constraint (R): {R} units")
    print(f"Constraint Satisfaction: {constrained_solution_max_dist:.2f} ≤ {R} ✓")
    print()
    
    # Find which zone has the maximum distance
    worst_zone_idx = np.argmax(min_distances_unconstrained)
    worst_zone_distance = min_distances_unconstrained[worst_zone_idx]
    nearest_station_idx = np.argmin(distances_to_unconstrained[worst_zone_idx])
    
    print(f"Critical Zone (farthest from any station):")
    print(f"  Zone: {zone_ids[worst_zone_idx]} (index {worst_zone_idx})")
    print(f"  Distance to nearest station: {worst_zone_distance:.2f} units")
    print(f"  Nearest station: {zone_ids[best_medoids[nearest_station_idx]]}")
    print()
    
    # Create professional visualization
    print("Creating visualization...")
    print()
    
    # Zerve design system colors
    bg_color_viz = '#1D1D20'
    primary_text_viz = '#fbfbff'
    secondary_text_viz = '#909094'
    accent_blue_viz = '#A1C9F4'
    accent_orange_viz = '#FFB482'
    accent_green_viz = '#8DE5A1'
    accent_coral_viz = '#FF9F9B'
    highlight_color_viz = '#ffd400'
    
    # Create figure
    fig_viz = plt.figure(figsize=(16, 7), facecolor=bg_color_viz)
    fig_viz.suptitle('Constrained K-Medoids Solution: Maximum Service Radius Enforcement', 
                     fontsize=16, color=primary_text_viz, fontweight='bold', y=0.98)
    
    # Create subplots
    ax1_viz = plt.subplot(1, 2, 1)
    ax2_viz = plt.subplot(1, 2, 2)
    
    for ax_viz in [ax1_viz, ax2_viz]:
        ax_viz.set_facecolor(bg_color_viz)
        for spine_viz in ax_viz.spines.values():
            spine_viz.set_color(secondary_text_viz)
            spine_viz.set_linewidth(0.5)
        ax_viz.tick_params(colors=primary_text_viz, labelsize=9)
        ax_viz.grid(True, alpha=0.15, color=secondary_text_viz, linestyle='-', linewidth=0.5)
    
    # LEFT PLOT: Service coverage with radius circles
    ax1_viz.set_title(f'Service Coverage (k={k}, R={R} units)', 
                     fontsize=12, color=primary_text_viz, pad=15, fontweight='bold')
    
    # Assign zones to nearest medoid
    assignments_viz = np.argmin(distances_to_unconstrained, axis=1)
    cluster_colors_viz = [accent_blue_viz, accent_orange_viz, accent_green_viz]
    
    # Plot zones by cluster
    for cluster_idx_viz in range(k):
        cluster_mask_viz = assignments_viz == cluster_idx_viz
        ax1_viz.scatter(x_coords[cluster_mask_viz], y_coords[cluster_mask_viz],
                       s=demand_weights[cluster_mask_viz] * 500,
                       c=cluster_colors_viz[cluster_idx_viz], alpha=0.4, 
                       edgecolors=cluster_colors_viz[cluster_idx_viz], linewidths=1.5,
                       label=f'Cluster {cluster_idx_viz + 1}')
    
    # Plot stations (medoids) with service radius circles
    for i_viz, idx_viz in enumerate(constrained_solution_medoids):
        # Station marker
        ax1_viz.scatter(x_coords[idx_viz], y_coords[idx_viz],
                       s=600, c=highlight_color_viz, marker='*', 
                       edgecolors=primary_text_viz, linewidths=2,
                       zorder=10, label=f'Station {i_viz + 1}: {zone_ids[idx_viz]}')
        
        # Service radius circle
        circle_viz = plt.Circle((x_coords[idx_viz], y_coords[idx_viz]), R,
                               fill=False, edgecolor=cluster_colors_viz[i_viz],
                               linestyle='--', linewidth=2, alpha=0.6)
        ax1_viz.add_patch(circle_viz)
    
    # Highlight critical zone (farthest from any station)
    ax1_viz.scatter(x_coords[worst_zone_idx], y_coords[worst_zone_idx],
                   s=400, facecolors='none', edgecolors=accent_coral_viz,
                   linewidths=3, marker='o', zorder=9,
                   label=f'Critical Zone: {zone_ids[worst_zone_idx]} (dist={worst_zone_distance:.1f})')
    
    ax1_viz.set_xlabel('X Coordinate', fontsize=10, color=primary_text_viz)
    ax1_viz.set_ylabel('Y Coordinate', fontsize=10, color=primary_text_viz)
    ax1_viz.legend(loc='upper left', fontsize=8, framealpha=0.9, 
                  facecolor=bg_color_viz, edgecolor=secondary_text_viz,
                  labelcolor=primary_text_viz)
    
    # RIGHT PLOT: Distance distribution
    ax2_viz.set_title('Distance to Nearest Station Distribution', 
                     fontsize=12, color=primary_text_viz, pad=15, fontweight='bold')
    
    # Create histogram
    bins_viz = np.linspace(0, max(min_distances_unconstrained) * 1.1, 20)
    n_viz, bins_viz, patches_viz = ax2_viz.hist(min_distances_unconstrained, bins=bins_viz,
                                                color=accent_blue_viz, alpha=0.7,
                                                edgecolor=primary_text_viz, linewidth=1)
    
    # Color bars based on constraint satisfaction
    for patch_viz, bin_left_viz in zip(patches_viz, bins_viz[:-1]):
        if bin_left_viz > R:
            patch_viz.set_facecolor(accent_coral_viz)
        else:
            patch_viz.set_facecolor(accent_green_viz)
    
    # Add constraint line
    ax2_viz.axvline(R, color=highlight_color_viz, linestyle='--', linewidth=2.5,
                   label=f'Max Radius Constraint (R={R})')
    
    # Add max distance line
    ax2_viz.axvline(constrained_solution_max_dist, color=accent_coral_viz, 
                   linestyle=':', linewidth=2,
                   label=f'Max Distance = {constrained_solution_max_dist:.1f}')
    
    ax2_viz.set_xlabel('Distance to Nearest Station', fontsize=10, color=primary_text_viz)
    ax2_viz.set_ylabel('Number of Zones', fontsize=10, color=primary_text_viz)
    ax2_viz.legend(loc='upper right', fontsize=9, framealpha=0.9,
                  facecolor=bg_color_viz, edgecolor=secondary_text_viz,
                  labelcolor=primary_text_viz)
    
    plt.tight_layout()
    
    print("Visualization created successfully!")

else:
    print("✗ The unconstrained solution does NOT satisfy the radius constraint.")
    print(f"  Need to increase R to at least {max_distance_unconstrained:.2f} units")

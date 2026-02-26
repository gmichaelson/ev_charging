import numpy as np
import matplotlib.pyplot as plt

# K-medoids clustering implementation for optimal charging station placement
# Goal: Find k=3 optimal charging station locations that minimize weighted distance

k = 3
max_iterations = 100
n_random_inits = 10  # Multiple random initializations to avoid local optima

print("=" * 80)
print("K-MEDOIDS CLUSTERING FOR OPTIMAL CHARGING STATION PLACEMENT")
print("=" * 80)
print()
print(f"Problem Setup:")
print(f"  Number of zones: {n_zones}")
print(f"  Number of stations to place (k): {k}")
print(f"  Maximum iterations: {max_iterations}")
print(f"  Random initializations: {n_random_inits}")
print()

def k_medoids_clustering(distance_matrix_array, demand_weights, k, max_iter=100):
    """
    K-medoids clustering algorithm to find optimal facility locations.
    
    Uses PAM (Partitioning Around Medoids) approach with weighted distances.
    """
    n = len(distance_matrix_array)
    
    # Step 1: Initialize - randomly select k medoids (station locations)
    medoid_indices = np.random.choice(n, size=k, replace=False)
    
    # Track objective value history
    objective_history = []
    
    for iteration in range(max_iter):
        # Step 2: Assignment - assign each zone to nearest medoid
        distances_to_medoids = distance_matrix_array[:, medoid_indices]
        assignments = np.argmin(distances_to_medoids, axis=1)
        
        # Calculate current objective value
        current_objective = calculate_total_weighted_distance(
            medoid_indices, distance_matrix_array, demand_weights
        )
        objective_history.append(current_objective)
        
        # Step 3: Update - for each cluster, find the best medoid
        new_medoid_indices = medoid_indices.copy()
        improved = False
        
        for cluster_idx in range(k):
            # Get all zones in this cluster
            cluster_members = np.where(assignments == cluster_idx)[0]
            
            if len(cluster_members) == 0:
                continue
            
            # Try each member as the new medoid and pick the best
            best_medoid = medoid_indices[cluster_idx]
            best_objective = current_objective
            
            for candidate in cluster_members:
                # Try this candidate as the new medoid
                test_medoids = new_medoid_indices.copy()
                test_medoids[cluster_idx] = candidate
                
                # Calculate objective with this configuration
                test_objective = calculate_total_weighted_distance(
                    test_medoids, distance_matrix_array, demand_weights
                )
                
                if test_objective < best_objective:
                    best_objective = test_objective
                    best_medoid = candidate
                    improved = True
            
            new_medoid_indices[cluster_idx] = best_medoid
        
        # Update medoids
        medoid_indices = new_medoid_indices
        
        # Check for convergence
        if not improved:
            break
    
    # Final objective
    final_objective = calculate_total_weighted_distance(
        medoid_indices, distance_matrix_array, demand_weights
    )
    
    return medoid_indices, final_objective, objective_history, iteration + 1


# Run k-medoids multiple times with different random initializations
print("Running K-medoids with multiple random initializations...")
print()

best_medoids = None
best_objective = float('inf')
best_history = None
best_iterations = 0

all_results = []

for init in range(n_random_inits):
    np.random.seed(init)  # Set seed for reproducibility
    medoids, objective, history, n_iters = k_medoids_clustering(
        distance_matrix_array, demand_weights, k, max_iterations
    )
    
    all_results.append({
        'medoids': medoids,
        'objective': objective,
        'history': history,
        'iterations': n_iters
    })
    
    print(f"Init {init + 1}/{n_random_inits}: Objective = {objective:.4f}, Iterations = {n_iters}")
    
    if objective < best_objective:
        best_objective = objective
        best_medoids = medoids
        best_history = history
        best_iterations = n_iters

print()
print("=" * 80)
print("OPTIMAL K-MEDOIDS SOLUTION (k=3)")
print("=" * 80)
print()

# Convert medoid indices to zone IDs
optimal_zone_ids = [zone_ids[idx] for idx in best_medoids]

print(f"Selected Charging Station Locations:")
for i, (idx, zone_id) in enumerate(zip(best_medoids, optimal_zone_ids)):
    print(f"  Station {i+1}: {zone_id} (index {idx})")
    print(f"    Coordinates: ({x_coords[idx]:.2f}, {y_coords[idx]:.2f})")
    print(f"    Demand weight: {demand_weights[idx]:.4f}")
    print()

print(f"Final Objective Value: {best_objective:.4f}")
print(f"Convergence: {best_iterations} iterations")
print()

# Compare with random placement
random_indices = [2, 8, 15]
random_objective = calculate_total_weighted_distance(
    random_indices, distance_matrix_array, demand_weights
)
random_zone_ids = [zone_ids[idx] for idx in random_indices]

print("Comparison with Random Placement:")
print(f"  Random stations: {random_zone_ids}")
print(f"  Random objective: {random_objective:.4f}")
print(f"  K-medoids objective: {best_objective:.4f}")
print(f"  Improvement: {((random_objective - best_objective) / random_objective * 100):.2f}%")
print()

# Store results for visualization
kmedoids_medoid_indices = best_medoids
kmedoids_zone_ids = optimal_zone_ids
kmedoids_objective = best_objective
kmedoids_history = best_history
kmedoids_iterations = best_iterations

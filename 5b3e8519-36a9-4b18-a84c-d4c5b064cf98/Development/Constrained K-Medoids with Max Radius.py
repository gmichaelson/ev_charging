import numpy as np

# Add maximum service radius constraint to the optimization problem
# Goal: Enforce that no zone can be more than R units from its nearest station

# Set maximum service radius constraint (based on unconstrained solution's max distance = 46.87)
R = 47  # Maximum distance from any zone to nearest station

print("=" * 80)
print("CONSTRAINED K-MEDOIDS WITH MAXIMUM SERVICE RADIUS")
print("=" * 80)
print()
print(f"Constraint Parameters:")
print(f"  Number of stations (k): {k}")
print(f"  Maximum service radius (R): {R} units")
print(f"  Total zones to serve: {n_zones}")
print()

# Calculate distance matrix statistics
print("Distance Matrix Statistics:")
max_dist = np.max(distance_matrix_array[np.triu_indices_from(distance_matrix_array, k=1)])
mean_dist = np.mean(distance_matrix_array[np.triu_indices_from(distance_matrix_array, k=1)])
median_dist = np.median(distance_matrix_array[np.triu_indices_from(distance_matrix_array, k=1)])
print(f"  Maximum pairwise distance: {max_dist:.2f}")
print(f"  Mean pairwise distance: {mean_dist:.2f}")
print(f"  Median pairwise distance: {median_dist:.2f}")
print()

def check_radius_constraint(medoid_indices, distance_matrix_array, max_radius):
    """
    Check if a solution satisfies the maximum service radius constraint.
    Returns (is_feasible, max_distance_to_nearest_station)
    """
    # For each zone, find distance to nearest medoid
    distances_to_medoids = distance_matrix_array[:, medoid_indices]
    min_distances = np.min(distances_to_medoids, axis=1)
    max_distance = np.max(min_distances)
    
    is_feasible = max_distance <= max_radius
    return is_feasible, max_distance


def constrained_k_medoids(distance_matrix_array, demand_weights, k, max_radius, max_iter=100):
    """
    Constraint-aware k-medoids algorithm with maximum service radius enforcement.
    Uses greedy heuristic to ensure feasibility at each step.
    """
    n = len(distance_matrix_array)
    
    # Greedy initialization: select medoids that minimize max distance while considering demand
    medoid_indices = []
    
    # Start with the zone that has highest centrality (minimum maximum distance to all other zones)
    max_distances_from_each = np.max(distance_matrix_array, axis=1)
    first_medoid = np.argmin(max_distances_from_each)
    medoid_indices.append(first_medoid)
    
    # Greedily add remaining medoids
    for _ in range(k - 1):
        # For each candidate, compute max distance to nearest medoid if we add it
        best_candidate = None
        best_max_dist = float('inf')
        best_objective = float('inf')
        
        for candidate in range(n):
            if candidate in medoid_indices:
                continue
            
            # Test adding this candidate
            test_medoids = medoid_indices + [candidate]
            test_medoids_array = np.array(test_medoids)
            
            # Check constraint
            is_feasible, max_dist = check_radius_constraint(test_medoids_array, distance_matrix_array, max_radius)
            
            if is_feasible:
                # Calculate objective
                obj = calculate_total_weighted_distance(test_medoids_array, distance_matrix_array, demand_weights)
                
                # Prefer solutions with better objective, but prioritize feasibility margin
                if max_dist < best_max_dist or (max_dist == best_max_dist and obj < best_objective):
                    best_candidate = candidate
                    best_max_dist = max_dist
                    best_objective = obj
        
        if best_candidate is None:
            # No feasible candidate found
            return None, None, None, None, False
        
        medoid_indices.append(best_candidate)
    
    medoid_indices = np.array(medoid_indices)
    
    # Now run PAM-style refinement with constraint checking
    objective_history = []
    
    for iteration in range(max_iter):
        # Assignment step
        distances_to_medoids = distance_matrix_array[:, medoid_indices]
        assignments = np.argmin(distances_to_medoids, axis=1)
        
        # Calculate current objective
        current_objective = calculate_total_weighted_distance(medoid_indices, distance_matrix_array, demand_weights)
        objective_history.append(current_objective)
        
        # Update step with constraint checking
        new_medoid_indices = medoid_indices.copy()
        improved = False
        
        for cluster_idx in range(k):
            cluster_members = np.where(assignments == cluster_idx)[0]
            
            if len(cluster_members) == 0:
                continue
            
            best_medoid = medoid_indices[cluster_idx]
            best_objective = current_objective
            
            for candidate in cluster_members:
                test_medoids = new_medoid_indices.copy()
                test_medoids[cluster_idx] = candidate
                
                # Check constraint first
                is_feasible, _ = check_radius_constraint(test_medoids, distance_matrix_array, max_radius)
                
                if not is_feasible:
                    continue  # Skip infeasible swaps
                
                # Calculate objective
                test_objective = calculate_total_weighted_distance(test_medoids, distance_matrix_array, demand_weights)
                
                if test_objective < best_objective:
                    best_objective = test_objective
                    best_medoid = candidate
                    improved = True
            
            new_medoid_indices[cluster_idx] = best_medoid
        
        medoid_indices = new_medoid_indices
        
        if not improved:
            break
    
    # Final validation
    is_feasible, max_dist = check_radius_constraint(medoid_indices, distance_matrix_array, max_radius)
    final_objective = calculate_total_weighted_distance(medoid_indices, distance_matrix_array, demand_weights)
    
    return medoid_indices, final_objective, objective_history, iteration + 1, is_feasible


# Run constrained k-medoids with multiple random seeds for robust initialization
print("Running Constrained K-Medoids Algorithm...")
print()

n_attempts = 10
best_constrained_medoids = None
best_constrained_objective = float('inf')
best_constrained_history = None
best_constrained_iterations = 0
best_constrained_max_dist = None
feasible_solutions = 0

for attempt in range(n_attempts):
    np.random.seed(attempt)
    
    medoids, objective, history, n_iters, is_feasible = constrained_k_medoids(
        distance_matrix_array, demand_weights, k, R, max_iterations
    )
    
    if medoids is not None and is_feasible:
        feasible_solutions += 1
        _, max_dist = check_radius_constraint(medoids, distance_matrix_array, R)
        
        print(f"Attempt {attempt + 1}/{n_attempts}: Feasible ✓  Objective = {objective:.4f}, Max Distance = {max_dist:.2f}, Iterations = {n_iters}")
        
        if objective < best_constrained_objective:
            best_constrained_objective = objective
            best_constrained_medoids = medoids
            best_constrained_history = history
            best_constrained_iterations = n_iters
            best_constrained_max_dist = max_dist
    else:
        print(f"Attempt {attempt + 1}/{n_attempts}: Infeasible ✗")

print()
print("=" * 80)
print("CONSTRAINED OPTIMIZATION RESULTS")
print("=" * 80)
print()

# Check unconstrained solution against constraint first
unconstrained_feasible, unconstrained_max_dist = check_radius_constraint(
    best_medoids, distance_matrix_array, R
)

if best_constrained_medoids is not None:
    # Convert to zone IDs
    constrained_zone_ids = [zone_ids[idx] for idx in best_constrained_medoids]
    
    print(f"✓ FEASIBLE SOLUTION FOUND")
    print()
    print(f"Selected Charging Station Locations:")
    for i, (idx, zone_id) in enumerate(zip(best_constrained_medoids, constrained_zone_ids)):
        print(f"  Station {i+1}: {zone_id} (index {idx})")
        print(f"    Coordinates: ({x_coords[idx]:.2f}, {y_coords[idx]:.2f})")
        print(f"    Demand weight: {demand_weights[idx]:.4f}")
        print()
    
    print(f"Objective Value: {best_constrained_objective:.4f}")
    print(f"Maximum Distance to Nearest Station: {best_constrained_max_dist:.2f} units")
    print(f"Service Radius Constraint (R): {R} units")
    print(f"Constraint Satisfaction: {best_constrained_max_dist:.2f} ≤ {R} ✓")
    print(f"Convergence: {best_constrained_iterations} iterations")
    print(f"Feasible solutions found: {feasible_solutions}/{n_attempts}")
    print()
    
    # Compare with unconstrained solution
    print("Comparison with Unconstrained K-Medoids:")
    print(f"  Unconstrained objective: {best_objective:.4f}")
    print(f"  Unconstrained max distance: {unconstrained_max_dist:.2f}")
    print(f"  Unconstrained feasible: {'✓' if unconstrained_feasible else '✗'}")
    print()
    print(f"  Constrained objective: {best_constrained_objective:.4f}")
    print(f"  Constrained max distance: {best_constrained_max_dist:.2f}")
    print(f"  Constrained feasible: ✓")
    print()
    
    if unconstrained_feasible:
        print(f"  Note: Unconstrained solution already satisfies radius constraint")
        print(f"  Objective difference: {abs(best_constrained_objective - best_objective):.4f}")
    else:
        print(f"  Price of constraint: {((best_constrained_objective - best_objective) / best_objective * 100):.2f}% worse objective")
    
else:
    print(f"✗ NO FEASIBLE SOLUTION FOUND")
    print()
    print(f"The problem with k={k} stations and R={R} units radius is infeasible.")
    print(f"Suggestions:")
    print(f"  - Increase maximum radius R (try R ≥ {unconstrained_max_dist:.2f})")
    print(f"  - Increase number of stations k")
    print(f"  - Relax service requirements")

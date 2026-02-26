import numpy as np

def calculate_total_weighted_distance(station_indices, distance_matrix_array, demand_weights):
    """
    Calculate the total weighted distance from each zone to its nearest charging station.
    
    This objective function is used for facility location optimization. It computes the sum
    of demand-weighted distances, where each zone's demand is multiplied by the distance
    to the closest charging station.
    
    Parameters
    ----------
    station_indices : array-like of int
        Indices of zones selected as charging station locations. Must be valid indices
        within the range [0, n_zones). Can be a list, tuple, or numpy array.
        Example: [0, 5, 12] means stations at zones 0, 5, and 12.
    
    distance_matrix_array : ndarray of shape (n_zones, n_zones)
        Symmetric matrix where element [i, j] represents the Euclidean distance between
        zone i and zone j. Must be a 2D numpy array with equal dimensions.
    
    demand_weights : ndarray of shape (n_zones,)
        Normalized demand weights for each zone, representing the relative charging demand.
        Must be a 1D numpy array. Higher values indicate higher demand.
    
    Returns
    -------
    float
        Total weighted distance metric. This is the sum across all zones of:
        (demand_weight[zone] * distance_to_nearest_station[zone])
        Lower values indicate better station placement.
    
    Raises
    ------
    ValueError
        If station_indices is empty
        If station_indices contains invalid zone indices
        If distance_matrix dimensions don't match
        If demand_weights length doesn't match number of zones
    TypeError
        If inputs are not array-like or numeric types
    
    Examples
    --------
    >>> # Place stations at zones 0, 5, and 10
    >>> objective_value = calculate_total_weighted_distance(
    ...     station_indices=[0, 5, 10],
    ...     distance_matrix_array=distance_matrix_array,
    ...     demand_weights=demand_weights
    ... )
    >>> print(f"Objective value: {objective_value:.2f}")
    
    >>> # Compare two configurations
    >>> config_a = [0, 5, 10]
    >>> config_b = [2, 8, 15]
    >>> obj_a = calculate_total_weighted_distance(config_a, distance_matrix_array, demand_weights)
    >>> obj_b = calculate_total_weighted_distance(config_b, distance_matrix_array, demand_weights)
    >>> print(f"Config A is better" if obj_a < obj_b else "Config B is better")
    
    Notes
    -----
    - The function assumes the distance matrix is symmetric (distance[i,j] = distance[j,i])
    - Zones selected as stations have zero distance to themselves
    - Time complexity: O(n_zones * k) where k is the number of stations
    - This is a common objective for p-median facility location problems
    """
    # Input validation
    if not isinstance(distance_matrix_array, np.ndarray):
        raise TypeError("distance_matrix_array must be a numpy array")
    
    if not isinstance(demand_weights, np.ndarray):
        raise TypeError("demand_weights must be a numpy array")
    
    if distance_matrix_array.ndim != 2:
        raise ValueError(f"distance_matrix_array must be 2D, got {distance_matrix_array.ndim}D")
    
    if distance_matrix_array.shape[0] != distance_matrix_array.shape[1]:
        raise ValueError(
            f"distance_matrix_array must be square, got shape {distance_matrix_array.shape}"
        )
    
    n_zones = distance_matrix_array.shape[0]
    
    if demand_weights.ndim != 1:
        raise ValueError(f"demand_weights must be 1D, got {demand_weights.ndim}D")
    
    if len(demand_weights) != n_zones:
        raise ValueError(
            f"demand_weights length ({len(demand_weights)}) must match "
            f"distance_matrix dimensions ({n_zones})"
        )
    
    # Convert station_indices to numpy array for easier handling
    station_indices = np.asarray(station_indices, dtype=int)
    
    if station_indices.size == 0:
        raise ValueError("station_indices cannot be empty - at least one station is required")
    
    if np.any(station_indices < 0) or np.any(station_indices >= n_zones):
        raise ValueError(
            f"All station_indices must be in range [0, {n_zones}), "
            f"got indices: {station_indices}"
        )
    
    # Core calculation: for each zone, find minimum distance to any station
    # Extract only the columns corresponding to station locations
    distances_to_stations = distance_matrix_array[:, station_indices]
    
    # For each zone (row), find the minimum distance to any station
    min_distances = np.min(distances_to_stations, axis=1)
    
    # Multiply by demand weights and sum
    total_weighted_distance = np.sum(demand_weights * min_distances)
    
    return total_weighted_distance


# Test the function with example configurations
print("=" * 80)
print("OBJECTIVE FUNCTION FOR EV CHARGING STATION PLACEMENT")
print("=" * 80)
print()

print("Function created successfully!")
print(f"Number of zones: {n_zones}")
print(f"Distance matrix shape: {distance_matrix_array.shape}")
print(f"Demand weights shape: {demand_weights.shape}")
print()

# Test case 1: Single station at zone 0
print("Test 1: Single station at zone 0")
obj_1 = calculate_total_weighted_distance([0], distance_matrix_array, demand_weights)
print(f"  Objective value: {obj_1:.4f}")
print()

# Test case 2: Three stations at zones 0, 12, 24
print("Test 2: Three stations at zones 0, 12, 24 (corners)")
obj_2 = calculate_total_weighted_distance([0, 12, 24], distance_matrix_array, demand_weights)
print(f"  Objective value: {obj_2:.4f}")
print(f"  Improvement vs single station: {((obj_1 - obj_2) / obj_1 * 100):.1f}%")
print()

# Test case 3: Five evenly distributed stations
print("Test 3: Five stations at zones 0, 6, 12, 18, 24 (distributed)")
obj_3 = calculate_total_weighted_distance([0, 6, 12, 18, 24], distance_matrix_array, demand_weights)
print(f"  Objective value: {obj_3:.4f}")
print(f"  Improvement vs three stations: {((obj_2 - obj_3) / obj_2 * 100):.1f}%")
print()

# Test case 4: Random configuration for comparison
random_stations = [2, 8, 15]
print(f"Test 4: Random configuration at zones {random_stations}")
obj_4 = calculate_total_weighted_distance(random_stations, distance_matrix_array, demand_weights)
print(f"  Objective value: {obj_4:.4f}")
print()

print("=" * 80)
print("VALIDATION TESTS")
print("=" * 80)
print()

# Validation test 1: Empty stations (should raise error)
print("Validation 1: Testing empty station list...")
try:
    calculate_total_weighted_distance([], distance_matrix_array, demand_weights)
    print("  ❌ ERROR: Should have raised ValueError")
except ValueError as e:
    print(f"  ✓ Correctly raised ValueError: {e}")
print()

# Validation test 2: Invalid station index (should raise error)
print("Validation 2: Testing invalid station index...")
try:
    calculate_total_weighted_distance([0, 50], distance_matrix_array, demand_weights)
    print("  ❌ ERROR: Should have raised ValueError")
except ValueError as e:
    print(f"  ✓ Correctly raised ValueError: {e}")
print()

print("All tests completed successfully!")
print()
print("The function is now available as a reusable asset on the canvas.")
print("You can call it with any station configuration to evaluate placement quality.")

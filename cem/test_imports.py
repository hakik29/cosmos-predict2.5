"""Test script to verify CEM module imports work correctly."""

print("Testing CEM module imports...")

try:
    from cem import (
        CEMOptimizationArguments,
        CEMSetupArguments,
        CosmosWorldModelAdapter,
        cem,
        compute_new_pose,
    )
    print("✓ All imports successful!")
    print(f"  - CEMOptimizationArguments: {CEMOptimizationArguments}")
    print(f"  - CEMSetupArguments: {CEMSetupArguments}")
    print(f"  - CosmosWorldModelAdapter: {CosmosWorldModelAdapter}")
    print(f"  - cem function: {cem}")
    print(f"  - compute_new_pose function: {compute_new_pose}")
except ImportError as e:
    print(f"✗ Import failed: {e}")
    exit(1)

print("\nAll CEM module components are accessible!")

# -*- coding: utf-8 -*-
import numpy as np
import aci_v4_1 as aci
import time

def generate_converged_field(dim=100, rank=5):
    """
    Generates a task field with rapid eigenvalue decay.
    phi* = sum lambda_i v_i where lambda_i decays exponentially.
    """
    # Random orthogonal matrices for eigenvectors
    q, _ = np.linalg.qr(np.random.randn(dim, dim))
    
    # Exponentially decaying eigenvalues
    indices = np.arange(dim)
    eigenvalues = np.exp(-0.5 * indices)  # Rapid decay
    
    # Field reconstruction
    # Using np.dot for compatibility if needed, though @ is standard
    diag_e = np.diag(eigenvalues)
    field = q.dot(diag_e).dot(q.T)
    return field

def test_samskara_compression():
    print("\n--- Testing Samskara Compression ---")
    dim = 200
    theta_core = np.random.randn(dim, dim) * 0.1
    theta_task_raw = generate_converged_field(dim=dim)
    theta_full_original = theta_core + theta_task_raw
    
    sparsity = 0.99
    seed = aci.SamskaraCompressor.compress_to_seed(theta_task_raw, sparsity=sparsity)
    
    theta_reconstructed = aci.SamskaraCompressor.reconstruct_from_seed(seed, theta_core)
    
    error = np.linalg.norm(theta_full_original - theta_reconstructed) / np.linalg.norm(theta_full_original)
    compression_ratio = dim / len(seed['s'])
    
    print("Target Sparsity: {}%".format(sparsity*100))
    print("Actual Compression Ratio: {:.1f}x".format(compression_ratio))
    print("Reconstruction Error (L2 Relative): {:.4%}".format(error))
    
    assert error < 0.03, "Error {} exceeds 3% bound!".format(error)
    print("Samskara Compression Test Passed")

def test_recursive_retrogression():
    print("\n--- Testing Recursive Retrogression ---")
    dim = 150
    theta_core = np.random.randn(dim, dim) * 0.01
    
    # Sequential tasks
    task_stack = []
    theta_state = theta_core.copy()
    
    for i in range(3):
        task_id = "Task_{}".format(chr(65+i))
        task_field = generate_converged_field(dim=dim)
        seed = aci.SamskaraCompressor.compress_to_seed(task_field, sparsity=0.99)
        task_stack.append((task_id, seed))
        # Use np.dot for compatibility
        theta_task = (seed['u'] * seed['s']).dot(seed['vh'])
        theta_state += theta_task
        print("Learned {}".format(task_id))

    # Retrogression
    print("Starting recursive retrogression...")
    theta_recovered = aci.RetrogressionEngine.recursive_retrogression(theta_state, task_stack.copy())
    
    error = np.linalg.norm(theta_recovered - theta_core)
    print("Retrogression Reconstitution Error: {}".format(error))
    
    assert error < 1e-10, "Retrogression failed to recover core precisely!"
    print("Recursive Retrogression Test Passed")

def test_timeline_branching():
    print("\n--- Testing Timeline Branching ---")
    dim = 100
    theta_core = np.random.randn(dim, dim) * 0.1
    brancher = aci.TimelineBrancher(theta_core)
    
    # Create branches
    seeds = {}
    for b_id in ['Alpha', 'Beta', 'Gamma']:
        task_field = generate_converged_field(dim=dim)
        seeds[b_id] = brancher.create_branch(b_id, theta_core + task_field)
        print("Created branch {}".format(b_id))
        
    # Switch to Beta
    theta_beta = brancher.switch_to_branch('Beta')
    print("Switched to Beta branch")
    
    # Verify Beta
    expected_beta = aci.SamskaraCompressor.reconstruct_from_seed(seeds['Beta'], theta_core)
    assert np.allclose(theta_beta, expected_beta)
    
    # Retrogress to core
    theta_back = brancher.retrogress_to_core()
    assert np.allclose(theta_back, theta_core)
    print("Timeline Branching Test Passed")

def test_energy_audit():
    print("\n--- Testing Energy Audit (50% Law) ---")
    dim = 50
    theta_core = np.zeros((dim, dim))
    theta_task = np.ones((dim, dim)) * 0.1
    
    # Learning cost: sum(|0.1 - 0|) = dim*dim * 0.1 = 2500 * 0.1 = 250
    E_avail = 500
    Val = 1000
    
    admissible, total_cost, fitness = aci.EnergyAuditor.energy_audit(theta_core, theta_task, E_avail, Val)
    
    print("Learning Cost (W_l): {}".format(aci.EnergyAuditor.estimate_learning_cost(theta_core, theta_task)))
    print("Total Cycle Cost (1.5 * W_l): {}".format(total_cost))
    print("Task Fitness: {:.2f}".format(fitness))
    print("Is Admissible (Budget {}): {}".format(E_avail, admissible))
    
    assert total_cost == 1.5 * aci.EnergyAuditor.estimate_learning_cost(theta_core, theta_task)
    
    # Test refusal
    admissible_low, _, _ = aci.EnergyAuditor.energy_audit(theta_core, theta_task, E_available=10, expected_value=Val)
    print("Is Admissible (Budget 10): {}".format(admissible_low))
    assert not admissible_low
    
    print("Energy Audit Test Passed")

if __name__ == "__main__":
    start_time = time.time()
    test_samskara_compression()
    test_recursive_retrogression()
    test_timeline_branching()
    test_energy_audit()
    print("\nTotal testing time: {:.4f}s".format(time.time() - start_time))
    print("\n--- ALL ACI v4.1 SPECIFICATIONS VALIDATED ---")

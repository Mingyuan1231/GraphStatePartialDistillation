"""Verify reversal in the joint qubit Hilbert space, without graph-label updates."""

from itertools import permutations, product

import numpy as np


def graph_basis(num_qubits, edges):
    bits = range(1 << num_qubits)
    graph_phases = [
        (-1) ** sum(((x >> i) & 1) * ((x >> j) & 1) for i, j in edges)
        for x in bits
    ]
    hadamard = np.array([[(-1) ** ((x & s).bit_count()) for s in bits] for x in bits])
    return np.asarray(graph_phases)[:, None] * hadamard / np.sqrt(len(bits))


def pauli_conjugate(rho, x_mask, z_mask):
    indices = np.arange(len(rho)) ^ x_mask
    phases = np.array([(-1) ** ((i & z_mask).bit_count()) for i in range(len(rho))])
    return np.outer(phases, phases) * rho[np.ix_(indices, indices)]


def accepted_check(n, edges, v, auxiliary_weights, p2=0.0, pm=0.0, biased=0.0):
    # The low n bits label physical target qubits. Auxiliary bit zero is the center.
    neighbors = sorted(j if i == v else i for i, j in edges if v in (i, j))
    support = [v, *neighbors]
    m = len(support)
    target_basis = graph_basis(n, edges)
    aux_basis = graph_basis(m, [(0, k) for k in range(1, m)])
    aux_rho = (aux_basis * auxiliary_weights) @ aux_basis.T
    assert abs(np.trace(aux_rho) - 1) < 1e-12
    x = np.arange(1 << (n + m))
    after_cnot = x.copy()
    for k, loc in enumerate(support):
        control, target = (n, v) if k == 0 else (loc, n + k)
        after_cnot ^= ((x >> control) & 1) << target
    # Physical measurement of X at the center and Z at every leaf, parity accepted.
    parity_observable = np.zeros((1 << m, 1 << m))
    for b in range(1 << m):
        parity_observable[b ^ 1, b] = (-1) ** ((b >> 1).bit_count())
    effect = (np.eye(1 << m) + (1 - 2 * pm) ** m * parity_observable) / 2
    channel = np.empty((1 << n, 1 << n))
    for s, psi in enumerate(target_basis.T):
        rho = np.kron(aux_rho, np.outer(psi, psi))
        rho = rho[np.ix_(after_cnot, after_cnot)]
        for k, loc in enumerate(support):
            if p2 > 0:
                noisy = (1 - p2) * rho
                for x1, z1, x2, z2 in product(range(2), repeat=4):
                    if any((x1, z1, x2, z2)):
                        x_mask = (x1 << loc) | (x2 << (n + k))
                        z_mask = (z1 << loc) | (z2 << (n + k))
                        noisy += (p2 / 15) * pauli_conjugate(rho, x_mask, z_mask)
                rho = noisy
            if k == 0 and biased > 0:
                # A correlated Y (target) and Z (auxiliary) fault.
                rho = (1 - biased) * rho + biased * pauli_conjugate(rho, 1 << v, (1 << v) | (1 << n))
        joint = rho.reshape(1 << m, 1 << n, 1 << m, 1 << n)
        retained = np.einsum("ba,aibj->ij", effect, joint)
        channel[:, s] = np.diag(target_basis.T @ retained @ target_basis)
    return channel


def propagate(channels, order, state):
    result = state.copy()
    for v in order:
        result = channels[v] @ result
    return result


def main():
    edges = [(0, 1), (1, 2)]
    rng = np.random.default_rng(143)
    # Vertex-dependent, correlated and anisotropic star supplies.
    supplies = [rng.dirichlet(np.arange(1, 2**m + 1)) for m in (2, 3, 2)]
    channels = [accepted_check(3, edges, v, weights, p2=0.06, pm=0.015)
                for v, weights in enumerate(supplies)]
    for channel in channels:
        np.testing.assert_allclose(channel, channel.T, atol=1e-13, rtol=0)
    test_state = rng.dirichlet(np.arange(1, 9))
    for order in [*permutations(range(3)), (0, 1), (0, 1, 0, 2)]:
        forward = propagate(channels, order, test_state)
        backward = propagate(channels, reversed(order), test_state)
        np.testing.assert_allclose(test_state @ forward, test_state @ backward, atol=1e-13, rtol=0)
    # On an edge, a parity-reversing, center-flipping biased fault breaks reciprocity.
    perfect = [1, 0, 0, 0]
    channels = [accepted_check(2, [(0, 1)], v, perfect, biased=0.1 if v == 0 else 0)
                for v in range(2)]
    assert np.max(abs(channels[0] - channels[0].T)) > 0.09
    p0 = np.array([4 / 5, 1 / 15, 1 / 15, 1 / 15])
    for order, expected_fidelity in (((0, 1), 1), ((1, 0), 108 / 109)):
        z = propagate(channels, order, p0)
        np.testing.assert_allclose([z.sum(), z[0] / z.sum()], [109 / 150, expected_fidelity],
                                   atol=1e-13, rtol=0)
    print("Joint-circuit checks passed for anisotropic supplies, partial and repeated "
          "sequences, and the symmetry-breaking biased Pauli fault.")


if __name__ == "__main__":
    main()

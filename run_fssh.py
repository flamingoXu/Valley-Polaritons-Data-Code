"""Propagate one initial structure with the production FSSH/IDA algorithm.

We referenced PYXAID and Hefei-NAMD when developing the code. Also  thanks for the help of Chat-gpt
For questions, contact xu.xuhui.work@outlook.com.

Environment
-----------
Run with Python and NumPy (checked with Python 3.13.5 and NumPy 2.1.3).
All other imports are from the Python standard library. This driver reads
prepared arrays and does not call PYXAID or Hefei-NAMD at run time.

From the directory containing the script and the example input, run:
    python run_fssh.py MoSe2_100K_LCP.npz --ic 0 --out example_output

Add --time-fs 2 for a quick test, or --disable-lrexc for the matched control.
The output is example_output/ic_000.npz. The input and output time unit is fs.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


# We propagate the electronic states in eV and fs. The SI constants below
# are used only to set the thermal momentum scale for the bare excitons.
HBAR = 0.6582119514      # eV fs
KB = 8.617333262e-5      # eV K^-1
M0 = 9.1093837015e-31    # kg
EVJ = 1.602176634e-19    # J per eV
HBARS = 1.054571817e-34  # J s

# RK4 propagation of the electronic wave functions.
def rk4(coefficients, hamiltonian, dt):
    """Integrate i hbar dc/dt = Hc and normalize each trajectory."""
    # The first axis indexes trajectories. H is fixed within this step.
    def derivative(amplitudes):
        return (-1j / HBAR) * np.einsum(
            "tij,tj->ti", hamiltonian, amplitudes, optimize=True
        )

    k1 = derivative(coefficients)
    k2 = derivative(coefficients + 0.5 * dt * k1)
    k3 = derivative(coefficients + 0.5 * dt * k2)
    k4 = derivative(coefficients + dt * k3)
    propagated = coefficients + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    norms = np.linalg.norm(propagated, axis=1)[:, None]
    return propagated / np.maximum(norms, 1e-15)

# Calculate the long-range electron–hole exchange interaction.
def exchange(dipoles, momentum, material):
    """Build the screened exchange matrix J for each bare-exciton trajectory."""
    # Q is in inverse angstroms. The Keldysh screening factor depends on |Q|.
    # The Q=0 term stays zero, avoiding division by zero in the prefactor.
    magnitude = np.sqrt(np.sum(momentum * momentum, axis=1))
    prefactor = np.zeros_like(magnitude)
    nonzero = magnitude > 0
    q = magnitude[nonzero]
    prefactor[nonzero] = 2 * np.pi * 14.399645478 / (
        material["kappa"] * q * (1 + material["r0_angstrom"] * q) * material["area"]
    )
    projected = (
        momentum[:, 0, None] * dipoles[None, :, 0]
        + momentum[:, 1, None] * dipoles[None, :, 1]
    )
    # Exchange is the outer product of the dipoles projected along Q.
    matrix = prefactor[:, None, None] * projected[:, :, None] * projected[:, None, :].conj()
    return 0.5 * (matrix + matrix.swapaxes(1, 2).conj())


def reflected(unfolded_step, frame_count):
    """Map extended time onto a forward or backward nuclear segment."""
    # For four frames, the traversal is 0, 1, 2, 3, 2, 1, 0, ...
    endpoint = frame_count - 1
    step = unfolded_step % (2 * endpoint)
    if step < endpoint:
        return step, 1
    return 2 * endpoint - step, -1


def frame_h(hamiltonians, step, direction):
    """Use the frame energies and the NAC of the traversed interval."""
    if direction > 0:
        return hamiltonians[step]

    # Backward traversal starts at step and crosses the preceding interval. 
    # Only the off-diagonal NAC changes sign; the energies stay at step.
    previous = hamiltonians[step - 1]
    current_energies = np.diag(np.diag(hamiltonians[step]))
    return current_energies - (previous - np.diag(np.diag(previous)))

# For the exchange channel, see J. Chem. Theory Comput. 2024, 20, 5408–5417.
def hop(coefficients, active, h0, exchange_matrix, dt, temperature, rng,
        boltzmann, window, overflow, ida):
    """Attempt hops, apply the channel-specific energy rules, and apply IDA.

    The counters returned are accepted hops (all, NAC, LRExc), rejected
    LRExc attempts, IDA collapses, and forced attempts, in that order.
    """
    trajectories = np.arange(len(active))
    active_amplitudes = coefficients[trajectories, active]
    density_active_row = active_amplitudes[:, None] * coefficients.conj()
    flux_factor = 2 * dt / (HBAR * np.maximum(abs(active_amplitudes)**2, 1e-12))

    # With rho_am = c_a c_m*, the signed a -> m flux uses the active
    # column H_ma. A fixed polariton J is shared; bare J varies by trajectory.
    nac_flux = flux_factor[:, None] * np.imag(density_active_row * h0[:, active].T)
    if exchange_matrix.ndim == 2:
        exchange_column = exchange_matrix[:, active].T
    else:
        exchange_column = exchange_matrix[trajectories, :, active]
    exchange_flux = flux_factor[:, None] * np.imag(density_active_row * exchange_column)
    nac_flux[trajectories, active] = 0
    exchange_flux[trajectories, active] = 0

    # Add signed contributions before clipping. Clipping the two channels
    # separately would discard cancellation between them.
    probability = np.maximum(nac_flux + exchange_flux, 0)
    total = probability.sum(axis=1)
    forced = total > 1 + 1e-12
    if np.any(forced) and overflow != "force_max":
        raise RuntimeError(f"probability overflow {total.max()}")

    attempt = forced | (rng.random(len(active)) < total)
    rows = np.flatnonzero(attempt)
    if not len(rows):
        return 0, 0, 0, 0, 0, int(forced.sum())

    # Sample a target from the cumulative probabilities. For an overflow
    # handled by force_max, use the state with the largest probability.
    target_draw = rng.random(len(rows))[:, None] * total[rows, None]
    target = np.argmax(np.cumsum(probability[rows], axis=1) >= target_draw, axis=1)
    forced_rows = forced[rows]
    target[forced_rows] = np.argmax(probability[rows[forced_rows]], axis=1)

    # Once a target is selected, assign the driving channel using only
    # its positive contributions. Keep the production RNG draw order.
    nac_part = np.maximum(nac_flux[rows, target], 0)
    exchange_part = np.maximum(exchange_flux[rows, target], 0)
    exchange_share = exchange_part / np.maximum(nac_part + exchange_part, 1e-30)
    exchange_driven = (
        (exchange_part > 0)
        & ((nac_part <= 0) | (rng.random(len(rows)) < exchange_share))
    )
    nac_driven = ~exchange_driven

    energies = np.real(np.diag(h0))
    energy_change = energies[target] - energies[active[rows]]
    accepted = np.ones(len(rows), dtype=bool)

    # LRExc uses the symmetric kBT window, including forced attempts.
    # NAC uses Boltzmann scaling for uphill attempts, except when forced.
    rejected_exchange = exchange_driven & (np.abs(energy_change) > window * KB * temperature)
    accepted[rejected_exchange] = False
    uphill_nac = nac_driven & ~forced_rows & (energy_change > 0)
    if boltzmann:
        accepted[uphill_nac] = (
            rng.random(uphill_nac.sum()) < np.exp(-energy_change[uphill_nac] / (KB * temperature))
        )
    active[rows[accepted]] = target[accepted]

    # IDA applies after every NAC-driven attempt, including a rejected one.
    # Collapse onto the resulting active state and retain its complex phase.
    decohered = rows[nac_driven] if ida else np.empty(0, dtype=int)
    if len(decohered):
        state = active[decohered]
        phase = coefficients[decohered, state]
        coefficients[decohered] = 0
        unit_phase = np.ones_like(phase)
        np.divide(phase, abs(phase), out=unit_phase, where=abs(phase) > 0)
        coefficients[decohered, state] = unit_phase

    return (
        int(accepted.sum()),
        int(np.sum(accepted & nac_driven)),
        int(np.sum(accepted & exchange_driven)),
        int(rejected_exchange.sum()),
        len(decohered),
        int(forced.sum()),
    )


def populations(coefficients, active, valley_k, valley_kp):
    """Return state and bright-valley populations for both estimators."""
    state_count = coefficients.shape[1]
    # out counts active states, while me averages squared coefficient magnitudes.
    # Project both estimates onto the same K and K' bright-exciton states.
    out = np.bincount(active, minlength=state_count) / len(active)
    me = np.mean(abs(coefficients)**2, axis=0)
    amplitude_k = np.einsum("i,ti->t", valley_k, coefficients)
    amplitude_kp = np.einsum("i,ti->t", valley_kp, coefficients)
    k_me = float(np.mean(abs(amplitude_k)**2))
    kp_me = float(np.mean(abs(amplitude_kp)**2))
    k_out = float(np.mean(abs(valley_k[active])**2))
    kp_out = float(np.mean(abs(valley_kp[active])**2))
    tv = 0.5 * np.abs(out - me).sum()
    return out, me, k_out, kp_out, k_me, kp_me, tv

# The prepared Hamiltonian inputs follow our PYXAID-style workflow.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Prepared NPZ input for one simulation case.")
    parser.add_argument("--ic", type=int, required=True, help="Zero-based initial structure index.")
    parser.add_argument("--out", required=True, help="Output directory.")
    parser.add_argument("--time-fs", type=float, help="Override the simulation duration in fs.")
    parser.add_argument("--disable-lrexc", action="store_true", help="Run the matched LRExc-off control.")
    args = parser.parse_args()

    # The NPZ stores both the nuclear-frame arrays and the JSON settings.
    # --ic selects an entry of the starting-frame grid, rather than a raw frame.
    data = np.load(args.input, allow_pickle=False)
    metadata = json.loads(str(data["meta"]))
    simulation = metadata["simulation"]
    material = metadata["material_params"]
    temperature = metadata["temperature_K"]
    initial_grid = simulation["initial_steps"]
    starts = np.arange(initial_grid["start"], initial_grid["stop"], initial_grid["stride"])
    start = int(starts[args.ic])
    trajectory_count = int(simulation["trajectories_per_initial"])
    dt = float(simulation["electronic_dt_fs"])
    nuclear_dt = float(simulation["nuclear_dt_fs"])
    duration = float(args.time_fs or simulation["total_time_fs"])
    substeps = round(nuclear_dt / dt)
    nuclear_steps = round(duration / nuclear_dt)
    rng = np.random.default_rng(int(simulation["seed"]) + 10000019 * args.ic)

    h0 = data["h0"]
    state_count = h0.shape[1]
    initial = int(data["initial"])
    coefficients = np.zeros((trajectory_count, state_count), dtype=complex)
    coefficients[:, initial] = 1
    active = np.full(trajectory_count, initial, dtype=int)
    bare = metadata["type"] == "bare"

    if bare:
        # Initialize the OU momentum process in its stationary Gaussian.
        # sigma is the standard deviation of one component in inverse angstroms.
        sigma = math.sqrt(material["exciton_mass_m0"] * M0 * KB * temperature * EVJ) / HBARS * 1e-10
        momentum = rng.normal(0, sigma, (trajectory_count, 2))
        decay = math.exp(-nuclear_dt / simulation["tau_Q_fs"])
        noise = sigma * math.sqrt(1 - decay * decay)
        bright_k, bright_kp = map(int, data["bright"])
        valley_k = np.eye(state_count)[bright_k]
        valley_kp = np.eye(state_count)[bright_kp]

    rows = []
    event_counts = np.zeros(6, dtype=np.int64)
    input_steps = int(simulation["input_steps"])
    for nuclear_step in range(nuclear_steps + 1):
        unfolded_step = start + nuclear_step
        if simulation.get("trajectory_boundary", "periodic") == "reflect":
            step, direction = reflected(unfolded_step, input_steps)
        else:
            step, direction = unfolded_step % input_steps, 1
        h_step = frame_h(h0, step, direction)

        if bare:
            if nuclear_step:
                momentum = decay * momentum + noise * rng.normal(size=momentum.shape)
            exchange_matrix = exchange(data["r"][step], momentum, material)
            mean_exchange = float(np.mean(np.abs(exchange_matrix[:, bright_k, bright_kp])))
            effective_exchange = windowed_exchange = photon = exciton = lp_gap = np.nan
        else:
            # For polaritons, J and the valley projections were prepared
            # in the instantaneous polariton basis before this run.
            exchange_matrix = data["j"][step]
            valley_k = data["valley_k"][step]
            valley_kp = data["valley_kp"][step]
            mean_exchange = float(np.mean(np.abs(exchange_matrix)))
            effective_exchange = float(data["j_eff"][step])
            windowed_exchange = float(data["j_eff_win"][step])
            photon = float(data["photon"][step, 0])
            exciton = 1 - photon
            lp_gap = float(data["lp_gap"][step])

        # Preserve scalar field order for the production aggregation scripts.
        # Exchange diagnostics describe the input J even in the LRExc-off run.
        state_observables = populations(coefficients, active, valley_k, valley_kp)
        rows.append((
            nuclear_step * nuclear_dt, *state_observables,
            mean_exchange, effective_exchange, windowed_exchange, photon, exciton, lp_gap,
            *event_counts,
        ))
        if nuclear_step == nuclear_steps:
            break

        # Hold the nuclear-frame couplings fixed during electronic substeps.
        dynamic_exchange = np.zeros_like(exchange_matrix) if args.disable_lrexc else exchange_matrix
        shape = (trajectory_count, state_count, state_count)
        nuclear_batch = np.broadcast_to(h_step, shape)
        exchange_batch = (
            np.broadcast_to(dynamic_exchange, shape) if dynamic_exchange.ndim == 2
            else dynamic_exchange
        )
        total_hamiltonian = nuclear_batch + exchange_batch
        for _ in range(substeps):
            coefficients = rk4(coefficients, total_hamiltonian, dt)
            event_counts += hop(
                coefficients, active, h_step, dynamic_exchange, dt, temperature, rng,
                simulation["boltzmann_uphill_nac"], simulation["lrexc_window_kBT"],
                simulation["probability_overflow"], simulation["ida"],
            )

    time = np.asarray([row[0] for row in rows])
    out = np.stack([row[1] for row in rows])
    me = np.stack([row[2] for row in rows])
    # scalar columns: K_out, Kp_out, K_me, Kp_me, TV, mean_J, J_eff,
    # J_eff_windowed, LP photon fraction, LP exciton fraction, LP gap,
    # accepted total/NAC/LRExc, rejected LRExc, IDA, forced attempts.
    scalar = np.asarray([row[3:] for row in rows], dtype=float)
    destination = Path(args.out)
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination / f"ic_{args.ic:03d}.npz",
        time=time, out=out, me=me, scalar=scalar,
    )


if __name__ == "__main__":
    main()

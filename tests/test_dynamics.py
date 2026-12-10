import numpy as np

from conjunction_toolkit.dynamics import (
    dynamics_2bp,
    propagate_2bp,
    propagate_2bp_stm,
)


MU_EARTH = 3.986004418e5  # km^3/s^2
R0 = 7200.0  # km
V0 = np.sqrt(MU_EARTH / R0)
T0 = 2.0 * np.pi * np.sqrt(R0**3 / MU_EARTH)

Y0 = np.array([
    R0, 0.0, 0.0,
    0.0, V0, 0.0,
])


def test_two_body_dynamics_circular_orbit() -> None:

    derivative = dynamics_2bp(0.0, Y0, MU_EARTH)

    expected = np.array([
        0.0,
        V0,
        0.0,
        -MU_EARTH / R0**2,
        0.0,
        0.0,
    ])

    np.testing.assert_allclose(
        derivative,
        expected,
        rtol=1e-14,
        atol=1e-14,
    )


def test_two_body_circular_orbit_closure() -> None:

    _, states = propagate_2bp(
        np.array([0.0, T0]),
        Y0,
        MU_EARTH,
    )

    final_state = states[:, -1]

    np.testing.assert_allclose(
        final_state[:3],
        Y0[:3],
        rtol=0.0,
        atol=1e-6,
    )

    np.testing.assert_allclose(
        final_state[3:],
        Y0[3:],
        rtol=0.0,
        atol=1e-9,
    )


def test_stm_against_central_finite_difference() -> None:

    time = np.array([0.0, 0.1 * T0])

    delta_y0 = np.array([
        1e-3, 0.0, 0.0,
        0.0, 1e-6, 0.0,
    ])

    _, _, Phi = propagate_2bp_stm(
        time,
        Y0,
        MU_EARTH,
    )

    _, states_plus = propagate_2bp(
        time,
        Y0 + delta_y0,
        MU_EARTH,
    )

    _, states_minus = propagate_2bp(
        time,
        Y0 - delta_y0,
        MU_EARTH,
    )

    delta_central = 0.5 * (
        states_plus[:, -1] - states_minus[:, -1]
    )

    delta_linear = Phi @ delta_y0

    np.testing.assert_allclose(
        delta_linear[:3],
        delta_central[:3],
        rtol=1e-5,
        atol=1e-9,
    )

    np.testing.assert_allclose(
        delta_linear[3:],
        delta_central[3:],
        rtol=1e-5,
        atol=1e-12,
    )


def test_stm_forward_backward_consistency() -> None:

    final_time = 0.2 * T0

    _, forward_states, Phi_forward = propagate_2bp_stm(
        np.array([0.0, final_time]),
        Y0,
        MU_EARTH,
    )

    final_state = forward_states[:, -1]

    _, backward_states, Phi_backward = propagate_2bp_stm(
        np.array([final_time, 0.0]),
        final_state,
        MU_EARTH,
    )

    recovered_state = backward_states[:, -1]

    np.testing.assert_allclose(
        recovered_state[:3],
        Y0[:3],
        rtol=0.0,
        atol=1e-7,
    )

    np.testing.assert_allclose(
        recovered_state[3:],
        Y0[3:],
        rtol=0.0,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        Phi_backward @ Phi_forward,
        np.identity(6),
        rtol=1e-7,
        atol=1e-7,
    )
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

def dynamics_2bp(t: float | np.ndarray,
                 y: np.ndarray,
                 mu: float) -> np.ndarray:

    r = y[0:3]
    v = y[3:6]
    rnorm = np.linalg.norm(r) 

    drdt = v
    dvdt = -mu*r/rnorm**3

    return np.concatenate((drdt, dvdt))

def dynamics_2bp_stm(t: float | np.ndarray,
                     y: np.ndarray,
                     mu: float) -> np.ndarray: 

    r = y[0:3]
    v = y[3:6]
    Phi = y[6:].reshape(6, 6)

    rnorm = np.linalg.norm(r) 

    drdt = v
    dvdt = -mu*r/rnorm**3
    dydt = np.concatenate((drdt, dvdt))

    G = mu * (
        3.0 * np.outer(r, r) / rnorm**5
        - np.identity(3) / rnorm**3
    )

    A = np.zeros((6, 6))
    A[:3, 3:] = np.identity(3)
    A[3:, :3] = G

    dPhidt = A @ Phi

    return np.concatenate((dydt, dPhidt.reshape(-1)))

def propagate_2bp(time: list[float] | np.ndarray, 
                  initial_state: np.ndarray, 
                  mu: float) -> tuple[np.ndarray]:

    if len(time) > 2:
        t_eval = time
    else:
        t_eval = None

    ode_fun = lambda t, y: dynamics_2bp(t, y, mu)

    sol = solve_ivp(fun=ode_fun, 
                    t_span=[time[0], time[-1]], 
                    y0=initial_state, 
                    method='DOP853', 
                    t_eval=t_eval, 
                    rtol=1e-12, 
                    atol=1e-12)

    return sol.t, sol.y

def propagate_2bp_stm(time: list[float] | np.ndarray, 
                      initial_state: np.ndarray, 
                      mu: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    if len(time) > 2:
        t_eval = time
    else:
        t_eval = None

    Phi0 = np.identity(6)

    ode_fun = lambda t, y: dynamics_2bp_stm(t, y, mu)

    sol = solve_ivp(fun=ode_fun, 
                    t_span=[time[0], time[-1]], 
                    y0= np.concatenate((initial_state, Phi0.reshape(-1))), 
                    method='DOP853', 
                    t_eval=t_eval, 
                    rtol=1e-12, 
                    atol=1e-12)

    y = sol.y[:6, :]
    Phi = sol.y[6:, -1].reshape(6, 6)
    Phi_evol = sol.y[6:, :]

    return sol.t, y, Phi, Phi_evol


if __name__ == "__main__":

    MU_EARTH = 3.986004418e5

    R0 = 7200.0
    T0 = 2*np.pi*np.sqrt(R0**3/MU_EARTH)
    V0 = np.sqrt(MU_EARTH/R0)

    r0 = np.array([R0, 0, 0])
    v0 = np.array([0, V0, 0])
    y0 = np.concatenate((r0, v0))

    time = np.linspace(0.0, 0.2*T0, 1000)

    t_fwd, y_fwd = propagate_2bp(time, y0, MU_EARTH)
    t_bwd, y_bwd = propagate_2bp(np.flip(time), y_fwd[:, -1], MU_EARTH)

    np.testing.assert_allclose(y_bwd[:, -1], y0, rtol=1e-7, atol=1e-7)

    delta_y0 = np.array([1e-3, 0.0, 0.0, 0.0, 1e-6, 0.0])

    _, y_stm = propagate_2bp_stm(time, y0, MU_EARTH)
    Phi_f = y_stm[6:, -1].reshape(6, 6)

    _, y_perturbed = propagate_2bp(
        time,
        y0 + delta_y0,
        MU_EARTH,
    )

    delta_y_nonlinear = y_perturbed[:, -1] - y_fwd[:, -1]
    delta_y_linear = Phi_f @ delta_y0

    np.testing.assert_allclose(
        delta_y_linear,
        delta_y_nonlinear,
        rtol=1e-5,
        atol=1e-5,
    )

    ax = plt.figure(1, [7, 7]).add_subplot(projection='3d')
    plt.plot(y_fwd[0, :], y_fwd[1, :], y_fwd[2, :])
    plt.show()


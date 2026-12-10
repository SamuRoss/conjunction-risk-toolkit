import numpy as np
from typing import Self

class Covariance: 

    def __init__(self, 
                 value: np.ndarray):
        self.value = value
        

    def get_diagonalized(self) -> np.ndarray:

        eigvals, Q = np.linalg.eigh(self.value)

        return eigvals, Q

    def get_eig(self) -> np.ndarray:
        
        eigvals = np.linalg.eigvalsh(self.value)
        
        return eigvals

    def force_symmetry(self) -> Self: 
        return Covariance(0.5*(self.value + self.value.T))

    def rotate(self, 
               angle: float) -> Self:

        rot_matrix = np.vstack(([np.cos(angle), -np.sin(angle)], 
                               [np.sin(angle), np.cos(angle)]))

        return Covariance(rot_matrix @ self.value @ rot_matrix.T)

    def propagate(self, 
                  state_transition_matrix: np.ndarray) -> Self:

        P_new = state_transition_matrix @ self.value @ state_transition_matrix.T

        return Covariance(P_new)





        
         

def combine_position_covariances(
    covariance_primary: Covariance,
    covariance_secondary: Covariance,
) -> Covariance:
    """Combine independent position covariances in a common frame."""

    validate_covariance(covariance_primary, 3)
    validate_covariance(covariance_secondary, 3)

    covariance_relative = covariance_primary.value + covariance_secondary.value

    return Covariance(covariance_relative)

def project_covariance_to_encounter_plane(
    relative_covariance: Covariance,
    rotation_inertial_to_encounter: np.ndarray,
) -> Covariance:
    """Project a 3D relative covariance into the 2D encounter plane."""

    validate_covariance(relative_covariance, 3)

    A = rotation_inertial_to_encounter[0:2, :]
    encounter_covariance = A @ relative_covariance.value @ A.T

    return Covariance(encounter_covariance)

def covariance_ellipse_points(
    covariance: Covariance,
    sigma_level: float = 1.0,
    number_of_points: int = 200,
    mean: np.ndarray = np.array([0, 0])
) -> np.ndarray:
    """Return centered points on a 2D covariance ellipse."""

    validate_covariance(covariance, 2)

    # Eigenvalues and Eigenvectors
    covsym = covariance.force_symmetry()
    Lambda, Q = covsym.get_diagonalized()
    Lambda = np.clip(Lambda, 0, None)

    # Semi-axes length
    semi_axes = sigma_level*np.sqrt(Lambda)

    # Unit Circle
    thetas = np.linspace(0, 2*np.pi, number_of_points+1)
    thetas = thetas[0:number_of_points]
    unit_circle = np.stack((np.cos(thetas), np.sin(thetas)), axis=1)

    # Ellipse
    ellipse_before_rotation = semi_axes*unit_circle
    ellipse = (Q @ ellipse_before_rotation.T).T

    return mean + ellipse

def transform_covariance(
    covariance_source: Covariance,
    rotation_source_to_target: np.ndarray,
) -> Covariance:
    """Transform a position or Cartesian-state covariance between frames."""

    if rotation_source_to_target.shape != (3, 3):
        raise ValueError("Rotation matrix must have shape (3, 3)")

    if covariance_source.value.shape == (3, 3):
        transformation = rotation_source_to_target
        expected_dimension = 3
    elif covariance_source.value.shape == (6, 6):
        transformation = np.kron(np.identity(2), rotation_source_to_target)
        expected_dimension = 6
    else:
        raise ValueError("Covariance must have shape (3, 3) or (6, 6)")

    validate_covariance(covariance_source, expected_dimension)
    rotated_covariance = transformation @ covariance_source.value @ transformation.T

    return Covariance(rotated_covariance)

def validate_covariance(
    covariance: Covariance,
    expected_dimension: int,
) -> None:
    """Raise ValueError if a covariance matrix is invalid."""

    expected_shape = (expected_dimension, expected_dimension)

    if covariance.value.shape != expected_shape:
        raise ValueError(
            f"Covariance must have shape {expected_shape} but received {covariance.value.shape}."
        )

    if not np.all(np.isfinite(covariance.value)):
        raise ValueError(
            "Covariance must contain only finite values."
        )

    if not np.allclose(
        covariance.value,
        covariance.value.T,
        rtol=1e-10,
        atol=1e-12,
    ):
        raise ValueError(
            "Covariance must be symmetric."
        )

    # Remove negligible numerical asymmetry before eigendecomposition.
    symmetric_covariance = covariance.force_symmetry()

    eigenvalues = symmetric_covariance.get_eig()

    scale = max(
        1.0,
        float(np.max(np.abs(eigenvalues))),
    )
    tolerance = 1e-12 * scale
    minimum_eigenvalue = float(np.min(eigenvalues))

    if minimum_eigenvalue < -tolerance:
        raise ValueError(
            "Covariance must be positive semidefinite. Minimum eigenvalue: {minimum_eigenvalue:.6e}."
        )


def validate_positive_definite_covariance(
    covariance: Covariance,
    expected_dimension: int,
) -> None:
    """Raise ValueError unless a covariance is numerically positive definite."""

    validate_covariance(covariance, expected_dimension)

    # Symmetrize Matrix
    P_sym = covariance.force_symmetry()

    # Eigenvalues 
    eigenvalues = P_sym.get_eig()

    # Raise ValueError if minimum eigenvalue does not satisfy tolerance
    scale = max(1.0, float(np.max(np.abs(eigenvalues))))
    tolerance = 1e-12*scale
    minimum_eigenvalue = float(np.min(eigenvalues))
    if minimum_eigenvalue <= tolerance:
        raise ValueError("Covariance must be positive definite")

def squared_mahalanobis(miss_vector: np.ndarray, 
                        covariance: Covariance):

    P_inv_mu = np.linalg.solve(covariance.value, miss_vector)

    return float(miss_vector.T @ P_inv_mu)

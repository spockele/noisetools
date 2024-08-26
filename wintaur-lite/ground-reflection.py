"""Module with the base equations for the ground reflection model.
Implementation based on the description by Arntzen [1]_ of the model by Embleton, Piercy and Daigle [2]_.

References
----------
.. [1] M. Arntzen, ‘Aircraft noise calculation and synthesis in a non-standard atmosphere’, Doctoral thesis,
    Delft University of Technology, Delft, Netherlands, 2014. [Online]. Available:
    https://doi.org/10.4233/uuid:c56e213c-82db-423d-a5bd-503554653413
.. [2] T. F. W. Embleton, J. E. Piercy, and G. A. Daigle, ‘Effective flow resistivity of ground surfaces determined by
    acoustical measurements’, The Journal of the Acoustical Society of America, vol. 74, no. 4, pp. 1239–1244,
    Oct. 1983, doi: 10.1121/1.390029.

"""
import numpy as np
import scipy.special as sps
from .constants import c


def spherical_wave_correction(num_distance: int | float | np.number | np.ndarray,
                              ) -> int | float | np.number | np.ndarray:
    """
    Determines the spherical wave correction factor of ground reflection (Eq. 3.18 in [1]_).

    Parameters
    ----------
    num_distance: int | float | np.number | np.ndarray
        Numerical distance(s) (w) as defined by Eq. 3.19 in [1]_.

    References
    ----------
    .. [1] M. Arntzen, ‘Aircraft noise calculation and synthesis in a non-standard atmosphere’, Doctoral thesis,
        Delft University of Technology, Delft, Netherlands, 2014. [Online]. Available:
        https://doi.org/10.4233/uuid:c56e213c-82db-423d-a5bd-503554653413
    """
    return 1 + 1j * num_distance * np.sqrt(np.pi) * np.exp(-num_distance ** 2) * sps.erfc(-1j * num_distance)


def numerical_distance(frequency:  int | float | np.number | np.ndarray, impedance: int | float | np.number | np.ndarray,
                       r2: int | float | np.number, theta: int | float | np.number,
                       ) -> int | float | np.number | np.ndarray:
    """
    Determines the numerical distance for the spherical wave correction of ground reflection (Eq. 3.19 in [1]_).

    Parameters
    ----------
    frequency:  int | float | np.number | np.ndarray
        Frequenc(y)(ies) at which to calculate the numerical distance (Hz)
    impedance: int | float | np.number | np.ndarray
        Normalised acoustic surface impedance(s) (Z), corresponding to the input frequenc(y)(ies) (-)
        IMPORTANT: must have same shape as "frequency"!!
    r2: int | float | np.number
        Travel path length of reflected sound (m)
    theta: int | float | np.number
        Ground grazing angle of reflected sound ray (rad)

    References
    ----------
    .. [1] M. Arntzen, ‘Aircraft noise calculation and synthesis in a non-standard atmosphere’, Doctoral thesis,
        Delft University of Technology, Delft, Netherlands, 2014. [Online]. Available:
        https://doi.org/10.4233/uuid:c56e213c-82db-423d-a5bd-503554653413
    """
    return np.sqrt(1j * (2 * np.pi * frequency / c) * (r2 / 2) * ((np.sin(theta) + (1 / impedance)) ** 2) /
                   (1 + (np.sin(theta) / impedance)))


def ground_impedance(frequency: int | float | np.number | np.ndarray, sigma_e: int | float | np.number,
                     ) -> int | float | np.number | np.ndarray:
    """
    Determines the normalised acoustic surface impedance of ground reflection (Eq. 3.20 in [1]_)

    Parameters
    ----------
    frequency: int | float | np.number | np.ndarray
        Frequenc(y)(ies) at which to calculate the ground impedance (Hz)
    sigma_e: int | float | np.number
        Effective flow resitivity of surface (Pa / m2 / s)

    References
    ----------
    .. [1] M. Arntzen, ‘Aircraft noise calculation and synthesis in a non-standard atmosphere’, Doctoral thesis,
        Delft University of Technology, Delft, Netherlands, 2014. [Online]. Available:
        https://doi.org/10.4233/uuid:c56e213c-82db-423d-a5bd-503554653413
    """
    return 1 + .0511 * (frequency / sigma_e) ** (-.75) + 0.0768j * (frequency / sigma_e) ** (-.73)

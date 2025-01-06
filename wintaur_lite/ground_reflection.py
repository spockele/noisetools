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

# Copyright 2024 Josephine Pockelé
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import scipy.special as sps
from .constants import c


__all__ = ['gnd_reflection', ]


def spherical_wave_correction(num_distance: int | float | complex | np.number | np.ndarray,
                              filter_ver: bool = True,
                              ) -> complex | np.complexfloating | np.ndarray:
    """
    Determines the spherical wave correction factor of ground reflection (Eq. 3.18 in [1]_).

    Parameters
    ----------
    num_distance: int | float | complex | np.number | np.ndarray
        Numerical distance(s) (w) as defined by Eq. 3.19 in [1]_.
    filter_ver: bool, optional (default = True)
        Used for verification, to obtain an unfiltered version of the spherical wave correction.

    References
    ----------
    .. [1] M. Arntzen, ‘Aircraft noise calculation and synthesis in a non-standard atmosphere’, Doctoral thesis,
        Delft University of Technology, Delft, Netherlands, 2014. [Online]. Available:
        https://doi.org/10.4233/uuid:c56e213c-82db-423d-a5bd-503554653413
    """
    fsph = np.zeros(num_distance.shape, dtype=complex)
    # Filter out certain values of the numerical distance to avoid NaNs. These were tested in the verification.
    #   The filter consists of two hyperbola in the complex plain, with semi-major axis a=26.5.
    #   The filter equations are: Re(w)^2 - Im(w)^2 = a^2, and Im(w)^2 - Re(w)^2 = a^2
    fltr_1 = np.real(num_distance) ** 2 - np.imag(num_distance) ** 2 <= 26.5 ** 2 if filter_ver \
        else np.ones(num_distance.shape, dtype=bool)
    fltr_2 = np.imag(num_distance) ** 2 - np.real(num_distance) ** 2 <= 26.5 ** 2 if filter_ver \
        else np.ones(num_distance.shape, dtype=bool)
    fltr = np.logical_and(fltr_1, fltr_2)
    # Splitting the equation over two lines to isolate the error function in any problems.
    fsph[fltr] = 1j * num_distance[fltr] * np.sqrt(np.pi) * np.exp(-num_distance[fltr] ** 2)
    fsph[fltr] = 1 + fsph[fltr] * sps.erfc(-1j * num_distance[fltr])

    return fsph


def numerical_distance(frequency:  int | float | np.number | np.ndarray,
                       impedance: int | float | complex | np.number | np.ndarray,
                       r2: int | float | np.number,
                       theta: int | float | np.number,
                       ) -> complex | np.complexfloating | np.ndarray:
    """
    Determines the numerical distance for the spherical wave correction of ground reflection (Eq. 3.19 in [1]_).

    Parameters
    ----------
    frequency:  int | float | np.number | np.ndarray
        Frequenc(y)(ies) at which to calculate the numerical distance (Hz)
    impedance: int | float | complex | np.number | np.ndarray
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


def gnd_impedance(frequency: int | float | np.number | np.ndarray,
                  sigma_e: int | float | np.number,
                  ) -> complex | np.complexfloating | np.ndarray:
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


def gnd_reflection(frequency: int | float | np.number | np.ndarray,
                   sigma_e: int | float | np.number,
                   src_xyz: np.ndarray[int | float | np.number, ],
                   rec_xyz: np.ndarray[int | float | np.number, ],
                   ) -> tuple[complex | np.complexfloating | np.ndarray,
                              complex | np.complexfloating | np.ndarray,
                              float | np.floating, float | np.floating]:
    """
    Calculation of the ground reflection correction (given the ground is at z=0 m) for a given source-receiver pair.
    Implementation based on the description by Arntzen [1]_ of the model by Embleton, Piercy and Daigle [2]_.

    Parameters
    ----------
    frequency: int | float | np.number | np.ndarray
        Frequenc(y)(ies) at which to calculate the ground reflection coefficient(s) (Hz)
    sigma_e: int | float | np.number
        Effective flow resitivity of surface (Pa / m2 / s)
    src_xyz: np.ndarray[int | float | np.number, ]
        Coordinate of the source location (x, y, z) (m)
    rec_xyz: np.ndarray[int | float | np.number, ]
        Coordinate of the receiver location (x, y, z) (m)

    Returns
    -------
    The ground reflection coefficient(s) at the given frequencies.

    References
    ----------
    .. [1] M. Arntzen, ‘Aircraft noise calculation and synthesis in a non-standard atmosphere’, Doctoral thesis,
        Delft University of Technology, Delft, Netherlands, 2014. [Online]. Available:
        https://doi.org/10.4233/uuid:c56e213c-82db-423d-a5bd-503554653413
    .. [2] T. F. W. Embleton, J. E. Piercy, and G. A. Daigle, ‘Effective flow resistivity of ground surfaces determined by
        acoustical measurements’, The Journal of the Acoustical Society of America, vol. 74, no. 4, pp. 1239–1244,
        Oct. 1983, doi: 10.1121/1.390029.

    """
    # Make sure the input coordinates have enough values.
    if src_xyz.size != 3:
        raise ValueError(f'Parameter src_xyz must have exactly 3 elements, but got {src_xyz.size} elements.')
    if rec_xyz.size != 3:
        raise ValueError(f'Parameter rec_xyz must have exactly 3 elements, but got {rec_xyz.size} elements.')

    if np.sign(src_xyz[2]) != np.sign(rec_xyz[2]) and not rec_xyz[2] == 0.:
        raise ValueError(f'Source and receiver z-coordinate should have the same sign, since the ground reflection '
                         f'function assumes the ground is at z=0 m.')
    # Reshape the coordinates to a workable form.
    src_xyz = src_xyz.reshape((3, 1))
    rec_xyz = rec_xyz.reshape((3, 1))

    # Calculate various distances between source and receiver points.
    ground_distance = np.sqrt((rec_xyz - src_xyz)[:2].T @ (rec_xyz - src_xyz)[:2])
    height_distance = abs(rec_xyz[2] + src_xyz[2])
    reflection_distance = np.sqrt(ground_distance ** 2 + height_distance ** 2)
    direct_distance = np.sqrt(ground_distance ** 2 + (rec_xyz[2] - src_xyz[2]) ** 2)

    # Calculate the grazing angle.
    theta = np.arctan2(height_distance, ground_distance)

    # Determine the wave reflection factor.
    impedance = gnd_impedance(frequency, sigma_e)
    wave_reflection = (impedance * np.sin(theta) - 1) / (impedance * np.sin(theta) + 1)
    # Determine the spherical correction factor.
    num_distance = numerical_distance(frequency, impedance, reflection_distance, theta)
    spherical_correction = spherical_wave_correction(num_distance)
    if np.any(np.isnan(spherical_correction)):
        print(np.min(np.abs(num_distance[np.isnan(spherical_correction)])))
        print(np.max(np.abs(num_distance[np.isnan(spherical_correction)])))
        print()
    # Combine into the reflection factor Q.
    reflection_factor = wave_reflection + (1 - wave_reflection) * spherical_correction

    # Get the wave numbers corresponding to the input frequencies.
    wave_number = 2 * np.pi * frequency / c

    # Calculate the two terms of Eq. 3.15 in [1].
    # Ignoring the 1/r factors, since that effectively represents the spherical spreading.
    direct_term = np.exp(1j * wave_number * direct_distance)
    reflect_term = reflection_factor * np.exp(1j * wave_number * reflection_distance)

    # Return the terms and distances. This way the atmospheric absorption can be added
    return direct_term, reflect_term, direct_distance, reflection_distance

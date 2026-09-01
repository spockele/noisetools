"""
Module with the implementation of the Embleton et al. [1]_ ground reflection model, with the Arntzen and Simons [2]_
coherence loss model. Also includes the implementation of the source intensity scaling law for wind turbine blades,
and the corresponding distributed source ground effect model, both by Pockelé et al. [3]_

References
----------
.. [1] T. F. W. Embleton, J. E. Piercy, and G. A. Daigle, ‘Effective flow resistivity of ground surfaces determined by
    acoustical measurements’, The Journal of the Acoustical Society of America, vol. 74, no. 4, pp. 1239–1244,
    Oct. 1983, doi: 10.1121/1.390029.
.. [2] M. Arntzen and D. G. Simons, ‘Ground Reflection with Turbulence Induced Coherence Loss in Flyover Auralization’,
    International Journal of Aeroacoustics, vol. 13, no. 5–6, pp. 449–462, Oct. 2014, doi: 10.1260/1475-472X.13.5-6.449.
.. [3] J. S. Pockelé, R. Merino-Martinez, and M. Snellen, ‘Quantification of modelled wind turbine noise ground
    reflections’, in Documenta of Forum Acusticum 2026, Graz, Austria: European Acoustics Association (EAA), 2026.

"""

# Copyright 2026 Josephine Pockelé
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

from noisetools.hawc2 import read_hawc2_aedata

import scipy.special as sps
from typing import Literal
import numpy as np

# Speed of sound in standard atmosphere ground level.
c = (1.4 * 287. * (273.15 + 15.)) ** .5

# Effective flow resistivity of different materials.
sigma_e_dict = {
    'snow': 25.,
    'forest': 50.,
    'grass': 250.,
    'dirt_roadside': 500.,
    'dirt': 5e3,
    'asphalt': 10e3,
    'concrete': 50e3,
    'plywood': 100e3,
    }


def spherical_wave_correction(num_distance: np.ndarray,
                              ) -> np.ndarray:
    """
    Determines the spherical wave correction factor of ground reflection (Eq. 3 in [1]_).

    Parameters
    ----------
    num_distance: int | float | complex | np.number | np.ndarray
        Numerical distance(s) (w) as obtained with the numerical_distance() function.

    References
    ----------
    .. [1] T. F. W. Embleton, J. E. Piercy, and G. A. Daigle, ‘Effective flow resistivity of ground surfaces determined
        by acoustical measurements’, The Journal of the Acoustical Society of America, vol. 74, no. 4, pp. 1239–1244,
        Oct. 1983, doi: 10.1121/1.390029.
    """
    fsph = np.zeros(num_distance.shape, dtype=complex)
    # Filter out certain values of the numerical distance to avoid overflows and divide-by-zeros.
    fltr = np.abs(np.real(num_distance)) < 26.5**2

    # Splitting the equation over two lines to isolate the error function in any problems.
    fsph[fltr] = 1j * np.sqrt(np.pi * num_distance[fltr]) * np.exp(-num_distance[fltr])
    fsph[fltr] = 1 + fsph[fltr] * sps.erfc(-1j * np.sqrt(num_distance[fltr]))

    return fsph


def numerical_distance(frequency:  np.ndarray,
                       impedance: np.ndarray,
                       r2: np.ndarray,
                       theta: np.ndarray,
                       ) -> np.ndarray:
    """
    Determines the numerical distance for the spherical wave correction of ground reflection (Eq. 12 in [1]_).
    Here Z1 / Z2 = 1 / Zn.

    Parameters
    ----------
    frequency: np.ndarray
        Frequencies at which to calculate the numerical distance (Hz)
    impedance: np.ndarray
        Normalised acoustic surface impedance(s) (Z), corresponding to the input frequencies, and grazing angles (-)
    r2: np.ndarray
        Travel path lengths of reflected sound (m)
    theta: np.ndarray
        Ground grazing angles of reflected sound (rad)

    Notes
    -----
    All input parameters must have matching shapes!

    References
    ----------
    .. [1] C. I. Chessell, ‘Propagation of noise along a finite impedance boundary’,
        The Journal of the Acoustical Society of America, vol. 62, no. 4, pp. 825–834, Oct. 1977, doi: 10.1121/1.381603.

    """
    return .5 * 1j * (2 * np.pi * frequency / c) * r2 * ((np.sin(theta) + (1 / impedance)) ** 2) / (1 + (np.sin(theta) / impedance))


def surface_impedance(frequency: np.ndarray,
                      sigma_e: int | float | np.number,
                      ) -> np.ndarray:
    """
    Determines the normalised acoustic surface impedance of ground reflection (Fig. 1 and Fig.2 in [1]_)
    Exponent signs flipped to avoid divide by 0 error

    Parameters
    ----------
    frequency: np.ndarray
        Frequencies at which to calculate the ground impedance (Hz)
    sigma_e: int | float | np.number
        Effective flow resitivity of surface (kPa s / m2)

    References
    ----------
    .. [1] M. E. Delany and E. N. Bazley, ‘Acoustical properties of fibrous absorbent materials’,
        Applied Acoustics, vol. 3, no. 2, pp. 105–116, Apr. 1970, doi: 10.1016/0003-682X(70)90031-9.

    """
    return 1 + 9.08 * (frequency / sigma_e) ** (-.75) - 1j * 11.9 * (frequency / sigma_e) ** (-.73)


def coherence_factor(frequency: np.ndarray,
                     src_z: np.ndarray,
                     rec_z: int | float | np.number,
                     ground_distance: np.ndarray,
                     direct_distance: np.ndarray,
                     turbulence_scale: int | float | np.number,
                     refraction_index: int | float | np.number,
                     ):
    """

    Parameters
    ----------
    frequency: np.ndarray
        (N+1)d numpy array of frequencies at which to calculate the ground reflection coefficient(s) (Hz)
    src_z: np.ndarray
        Nd numpy array containing the z coordinates of the source locations (m)
    rec_z: int | float | np.number
        z coordinate of the receiver location (m)
    ground_distance: np.ndarray
        (N+1)d numpy array containing the ground distance between the source and receiver, as calculated by
        ground_effect_single(). The shape of this array should be (*src_z.shape, 1).
    direct_distance: np.ndarray
        (N+1)d numpy array propagation distance r1 of the direct sound ray, as calculated by
        ground_effect_single(). The shape of this array should be (*src_z.shape, 1).
    turbulence_scale: int | float | np.number
        Outer scale of turbulence (m).
    refraction_index: int | float | np.number
        Fluctuating index of refraction of the turbulence.

    Returns
    -------
    numpy.ndarray
        (N+1)d array with the same shape as frequency, containing the coherence factor T for all source-receiver pairs,
        at all given frequencies.

    References
    ----------
    .. [1] G. A. Daigle, ‘Effects of atmospheric turbulence on the interference of sound waves above a finite impedance
        boundary’, The Journal of the Acoustical Society of America, vol. 65, no. 1, pp. 45–49, Jan. 1979,
        doi: 10.1121/1.382265.
    .. [2] M. Arntzen and D. G. Simons, ‘Ground Reflection with Turbulence Induced Coherence Loss in Flyover
        Auralization’, International Journal of Aeroacoustics, vol. 13, no. 5–6, pp. 449–462, Oct. 2014,
        doi: 10.1260/1475-472X.13.5-6.449.
    """
    src_z = src_z.reshape((*src_z.shape, 1))

    # Defined by [1]_.
    delta = ground_distance / ((2 * np.pi * frequency / c) * turbulence_scale ** 2)
    omega = np.sqrt(1 + 1 / (delta ** 2)) - 1

    ## Terms in the second half of Eq. 15 [1]_.
    # Very common term in Eq. 15 [1]_ (delta (2 omega)^1/2).
    termc = delta * np.sqrt(2 * omega)
    # Common factor in I1 (Eq. 14 [1]_) and I2 (Eq. 15 [1]_).
    factc = np.sqrt(np.pi) * refraction_index * direct_distance * turbulence_scale * (2 * np.pi * frequency / c) ** 2
    # Fraction before the brackets in Eq. 15 [1]_.
    fact1 = 1 / ((omega + 1) * np.sqrt(8 * omega) * delta ** 2)
    # First term between brackets in Eq. 15 [1]_.
    term1 = (delta * omega / 2) * np.log((1 + termc) / (1 - termc))
    # Second and third terms between brackets in Eq. 15 [1]_.
    term2 = np.atan2(delta * omega, 1 - termc) + np.atan2(delta * omega, 1 + termc)

    # Eq. 12 [1]_.
    sigma_t2 = .5 * factc * (1 + fact1 * (term1 + term2))

    # Eq. 10 [2]_.
    h = 1 / (.5 * (1 / np.abs(src_z) + 1 / np.abs(rec_z)))
    # Eq. 9 [2]_.
    rho = np.sqrt(np.pi) * turbulence_scale * sps.erf(h / turbulence_scale) / (2 * h)

    return np.exp(-sigma_t2 * (1 - rho))


def ground_effect_single(frequency: np.ndarray,
                         sigma_e: int | float | np.number,
                         src_xyz: tuple[np.ndarray, np.ndarray, np.ndarray],
                         rec_xyz: tuple[int | float | np.number, int | float | np.number, int | float | np.number],
                         coherence_loss: tuple[int | float | np.number, int | float | np.number] | Literal[0, 1] = 1,
                         reflect_factor: np.ndarray | Literal[1] = 1,
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,]:
    """
    Calculation of the acoustic ground effect (given the ground is at z=0 m) for point source-receiver pairs.
    Implementation of the model by Embleton, Piercy and Daigle [1]_, using the single-parameter impedance model by
    Delany and Bazley [2]_. This code also includes the coherence loss model by Arntzen and Simons [3]_.

    Parameters
    ----------
    frequency: np.ndarray
        1d numpy array of frequencies at which to calculate the ground reflection coefficient(s) (Hz)
    sigma_e: int | float | np.number
        Effective flow resitivity of surface (kPa s / m2)
    src_xyz: tuple[np.ndarray, np.ndarray, np.ndarray]
        Three Nd numpy arrays containing the coordinates of the source locations (x, y, z) (m)
        The shapes of these arrays should match exactly!
    rec_xyz: tuple[int | float | np.number, int | float | np.number, int | float | np.number]
        Tuple containing the coordinate of the receiver location (x, y, z) (m)
    coherence_loss: tuple[int | float | np.number, int | float | np.number] | Literal[0, 1], optional (default = 1)
        Parameter to set the coherence loss modelling to account for the turbulent atmosphere. There are three options:
          1) Tuple defining the outer scale of turbulence (m), and fluctuating index of refraction of the turbulence.
            These parameters are used to calculate the turbulence coherence loss factor T and reciprocate factor R,
            as defined by Arntzen and Simons [3]_.
          2) Integer 0: applies full coherence loss (T=0) to the ground effect. Effectively reduces the ground effect to
            p / p0 = 1 / r1 + |Q| / r2
          3) Integer 1: no coherence loss is modelled (T=1). Models the ground effect as
            p / p0 = exp(ikr1) / r1 + Q exp(ikr2) / r2
    reflect_factor: np.ndarray | Literal[1], optional (default = 1)
        (N+1)d numpy array containing correction factor(s) to add to the reflected signal. The correction factors
        are applied to the reflection factor Q. The first axes correspond to the axes of the src_xyz arrays, the last
        axis corresponds to the frequency array.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,]
        Tuple of 4 (N+1)d numpy array containing the acoustic ground effect at the receiver position, corresponding to
        the source locations and frequencies.
        The first N axes of each array correspond to the source locations, the last axis corresponds
        to the acoustic frequency.

    References
    ----------
    .. [1] T. F. W. Embleton, J. E. Piercy, and G. A. Daigle, ‘Effective flow resistivity of ground surfaces determined
        by acoustical measurements’, The Journal of the Acoustical Society of America, vol. 74, no. 4, pp. 1239–1244,
        Oct. 1983, doi: 10.1121/1.390029.
    .. [2] M. E. Delany and E. N. Bazley, ‘Acoustical properties of fibrous absorbent materials’,
        Applied Acoustics, vol. 3, no. 2, pp. 105–116, Apr. 1970, doi: 10.1016/0003-682X(70)90031-9.
    .. [3] M. Arntzen and D. G. Simons, ‘Ground Reflection with Turbulence Induced Coherence Loss in Flyover
        Auralization’, International Journal of Aeroacoustics, vol. 13, no. 5–6, pp. 449–462, Oct. 2014,
        doi: 10.1260/1475-472X.13.5-6.449.

    """
    # Make sure the input coordinates have enough values.
    if len(src_xyz) != 3:
        raise ValueError(f'Parameter src_xyz must have exactly 3 elements. Got {len(src_xyz)} elements.')
    elif (src_xyz[0].shape != src_xyz[1].shape) | (src_xyz[0].shape != src_xyz[2].shape) | (src_xyz[1].shape != src_xyz[2].shape):
        raise ValueError(f'All arrays in src_xyz require the same shape: got shapes ({src_xyz[0].shape}, {src_xyz[1].shape}, {src_xyz[2].shape}).')

    if len(rec_xyz) != 3:
        raise ValueError(f'Parameter rec_xyz must have exactly 3 elements. Got {len(rec_xyz)} elements.')

    if np.any(np.sign(src_xyz[2]) != np.sign(rec_xyz[2])) and not rec_xyz[2] == 0.:
        raise ValueError(f'Source and receiver z-coordinate should have the same sign, since the ground reflection '
                         f'function assumes the ground is at z=0 m.')

    base_shape = src_xyz[0].shape

    # Calculate various distances between source(s) and receiver.
    ground_distance = np.sqrt((rec_xyz[0] - src_xyz[0]) ** 2 + (rec_xyz[1] - src_xyz[1]) ** 2)
    direct_distance = np.sqrt(ground_distance ** 2 + (rec_xyz[2] - src_xyz[2]) ** 2).reshape((*base_shape, 1))
    reflection_distance = np.sqrt(ground_distance ** 2 + (rec_xyz[2] + src_xyz[2]) ** 2).reshape((*base_shape, 1))

    # Calculate the grazing angle(s).
    theta = np.arctan2(np.abs(rec_xyz[2] + src_xyz[2]), ground_distance).reshape((*base_shape, 1))

    # Reshape to add a frequency axis.
    theta = theta.reshape((*base_shape, 1))

    # Filter frequency and reshape to the full array.
    frequency = frequency[frequency > 0]
    frequency_shape = (theta.ndim - 1) * [1, ] + [-1, ]
    frequency = frequency.reshape(frequency_shape)
    # Fill all dimensions with the same frequency array.
    for axis in range(frequency.ndim - 1):
        frequency = np.repeat(frequency, theta.shape[axis], axis=axis)

    # Determine the ground impedance.
    impedance = surface_impedance(frequency, sigma_e)
    # Eq. 4 in Chessell (1977) (Z1 / Z2 = 1 / Zn)
    wave_reflection = (impedance * np.sin(theta) - 1) / (impedance * np.sin(theta) + 1)
    # Calculate the reflection factor Q = Rp + (1-Rp)*F(w).
    reflection_factor = wave_reflection + (1 - wave_reflection) * spherical_wave_correction(
        numerical_distance(frequency, impedance, reflection_distance, theta))

    ground_distance = ground_distance.reshape((*base_shape, 1))

    if isinstance(coherence_loss, tuple):
        coherence_loss = coherence_factor(frequency,
                                          src_xyz[2], rec_xyz[2],
                                          ground_distance, direct_distance,
                                          coherence_loss[0], coherence_loss[1],
                                          )
        reciprocal_factor = np.sqrt(np.abs(reflection_factor) ** 2 + 2 * np.abs(reflection_factor) * coherence_loss + 1)
        reciprocal_factor = reciprocal_factor - np.abs(reflection_factor) * coherence_loss

    elif coherence_loss == 0:
        reciprocal_factor = np.sqrt(direct_distance ** 2 * np.abs(reflection_factor) ** 2 / reflection_distance ** 2 + 1)
    elif coherence_loss == 1:
        reciprocal_factor = 1

    else:
        raise ValueError(f'Unexpected value for parameter coherence_loss. Expected tuple[float, float] or Literal[0, 1]')

    # Save memory by removing unused variables.
    del src_xyz
    del rec_xyz
    # Save memory by removing unused arrays.
    del ground_distance
    del theta
    del impedance
    del wave_reflection

    # Calculate the two terms of Eq. 3.15 in [1].
    # Ignoring the 1/r factors, since that effectively represents the spherical spreading.
    direct_term = reciprocal_factor * np.exp(1j * (2 * np.pi * frequency / c) * direct_distance)
    reflect_term = reflect_factor * coherence_loss * reflection_factor * np.exp(1j * (2 * np.pi * frequency / c) * reflection_distance)

    # Save memory by removing unused arrays.
    del frequency

    # Return the terms and distances. This way the atmospheric absorption can be added
    return direct_term, reflect_term, direct_distance, reflection_distance

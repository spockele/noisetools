"""
Module with the implementation of the propagation models of this auralisation code. This implementation combines:
    1. the Embleton et al. [1]_ ground reflection model, with the Arntzen and Simons [2]_ coherence loss model,
    2. the source intensity scaling law for wind turbine blades, proposed by Pockelé et al. [3]_,
    3. the corresponding distributed source ground effect model by Pockelé et al. [3]_,
    4. the ISO model for atmospheric absorption by Bass et al. [4]_, [5]_.

References
----------
.. [1] T. F. W. Embleton, J. E. Piercy, and G. A. Daigle, ‘Effective flow resistivity of ground surfaces determined by
    acoustical measurements’, The Journal of the Acoustical Society of America, vol. 74, no. 4, pp. 1239–1244,
    Oct. 1983, doi: 10.1121/1.390029.
.. [2] M. Arntzen and D. G. Simons, ‘Ground Reflection with Turbulence Induced Coherence Loss in Flyover Auralization’,
    International Journal of Aeroacoustics, vol. 13, no. 5–6, pp. 449–462, Oct. 2014, doi: 10.1260/1475-472X.13.5-6.449.
.. [3] J. S. Pockelé, R. Merino-Martinez, and M. Snellen, ‘Quantification of modelled wind turbine noise ground
    reflections’, in Documenta of Forum Acusticum 2026, Graz, Austria: European Acoustics Association (EAA), 2026.
.. [4] H. E. Bass, L. C. Sutherland, and A. J. Zuckerwar, ‘Atmospheric absorption of sound: Update’,
    The Journal of the Acoustical Society of America, vol. 88, no. 4, pp. 2019–2021, Oct. 1990,
    doi: 10.1121/1.400176.
.. [5] H. E. Bass, L. C. Sutherland, A. J. Zuckerwar, D. T. Blackstock, and D. M. Hester, ‘Atmospheric absorption
    of sound: Further developments’, The Journal of the Acoustical Society of America, vol. 97, no. 1, pp. 680–683,
    Jan. 1995, doi: 10.1121/1.412989.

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
    'perfect': -1,
    'absorb': 0,
    }


def source_intensity_scaling(station_r: np.ndarray,
                             rotor_speed: float,
                             flow_speed: float,
                             hub_r: float,
                             ae_fpath: str,
                             aeset: int=1,
                             ) -> np.ndarray:
    """
    Calculate the source intensity scaling law for a wind turbine rotor blade.

    Parameters
    ----------
    station_r: np.ndarray
        Array with blade stations (as radius in m) for which to calculate the scaling law. Should be 0 <= r <= R.
    rotor_speed: np.ndarray
        Rotational speed of the turbine rotor (rad/s).
    flow_speed: np.ndarray
        Tip-speed ratio of the turbine blade (-).
    hub_r: float
        Radius of the wind turbine hub.
    ae_fpath: str
        File path of the HAWC2 aerodynamic definition of the turbine blade.
    aeset: int, optional (default=1)
        Selects the aerodynamic set from the HAWC2 definition file.

    Returns
    -------
    np.ndarray containing the scaling law values at the input blade stations. Same shape as rr.

    """
    # Read the aerodynamic blade design from the HAWC2 input file.
    ae_dat = read_hawc2_aedata(ae_fpath, aeset=aeset)
    # Interpolate the HAWC2 file to find c/R.
    chord = np.interp(station_r, ae_dat.index.to_numpy(), ae_dat['c'].to_numpy())

    # Determine the local flow speed over the blade section, using the velocity triangle.
    section_speed = np.sqrt(((station_r + hub_r) * rotor_speed) ** 2 + flow_speed ** 2)

    # Approximate the Reynolds number at the blade stations, based on the chord length.
    reynolds = section_speed * chord * 1.225 / 1.79e-5

    # Approximate the boundary layer thickness.
    delta_star = np.zeros(reynolds.shape)
    delta_star[reynolds > 0] = .376 * chord[reynolds > 0] * (reynolds[reynolds > 0]) ** (-.2)

    # Return the scaling law.
    return delta_star * chord ** 2 * (section_speed / c) ** 5


def atmospheric_absorption(frequency: np.ndarray,
                           humidity: float,
                           pressure: float,
                           temperature: float,
                           ) -> np.ndarray:
    """
    Equation to determine the atmospheric absorption coefficient alpha (Eq. 3 in [1]_).

    Parameters
    ----------
    frequency: numpy.ndarray
        Frequency or array of frequencies to calculate absorption coefficient at (Hz)
    humidity: int | float | numpy.number
        Relative humidity (%)
    pressure: int | float | numpy.number
        Air pressure (Pa)
    temperature: int | float | numpy.number
        Air temperature (K)

    Returns
    -------
    The atmospheric absorption coefficient(s) at the given input conditions, in the same shape as the input frequencies.

    References
    ----------
    .. [1] H. E. Bass, L. C. Sutherland, and A. J. Zuckerwar, ‘Atmospheric absorption of sound: Update’,
        The Journal of the Acoustical Society of America, vol. 88, no. 4, pp. 2019–2021, Oct. 1990,
        doi: 10.1121/1.400176.
    .. [2] H. E. Bass, L. C. Sutherland, A. J. Zuckerwar, D. T. Blackstock, and D. M. Hester, ‘Atmospheric absorption
        of sound: Further developments’, The Journal of the Acoustical Society of America, vol. 97, no. 1, pp. 680–683,
        Jan. 1995, doi: 10.1121/1.412989.

    """
    # Reference pressure and temperature to calculate the atmospheric absorption.
    p_0 = 101325.
    t_0 = 293.15

    # Water vapour saturation pressure (Eq. 2 in [2]_).
    p_sat = p_0 * 10 ** (-6.8346 * (273.16 / temperature) ** 1.261 + 4.6151)
    # Determine absolute humidity from relative (Eq. 4 in [1]_).
    humidity_abs = humidity * p_sat / pressure

    # Nitrogen resonance frequency (Eq. 2 in [1]_).
    f_rn = (pressure / p_0) * ((t_0 / temperature) ** .5)
    f_rn = f_rn * (9. + 280. * humidity_abs * np.exp(-4.17 * ((t_0 / temperature) ** (1 / 3) - 1)))
    # Oxygen resonance frequency (Eq. 3 in [1]_).
    f_ro = (pressure / p_0) * (24. + 4.04e4 * humidity_abs * (.02 + humidity_abs) / (.391 + humidity_abs))

    # Determine the terms of the absorption coefficient (Eq. 1 in [1]_).
    term_1 = 1.84e-11 * ((pressure / p_0) ** (-1.) * (temperature / t_0) ** .5)
    term_2 = 1.278e-2 * np.exp(-2239.1 / temperature) / (f_ro + frequency ** 2 / f_ro)
    term_3 = 1.068e-1 * np.exp(-3352. / temperature) / (f_rn + frequency ** 2 / f_rn)

    # Return the absorption coefficient
    return (term_1 + (term_2 + term_3) * (t_0 / temperature) ** 2.5) * frequency ** 2


def spherical_wave_correction(frequency: np.ndarray | None,
                              impedance: np.ndarray | None,
                              r2: np.ndarray | None,
                              theta: np.ndarray | None,
                              w: np.ndarray | None = None,
                              ) -> np.ndarray:
    """
    Determines the spherical wave correction factor of ground reflection.

    Parameters
    ----------
    frequency: np.ndarray
        Frequencies at which to calculate the numerical distance (Hz).
    impedance: np.ndarray
        Normalised acoustic surface impedance(s) (Z), corresponding to the input frequencies, and grazing angles (-).
    r2: np.ndarray
        Travel path lengths of reflected sound (m).
    theta: np.ndarray
        Ground grazing angles of reflected sound (rad).
    w: np.ndarray, optional
        Overwrite of the numerical distance for the verification of this function.

    Notes
    -----
    For the verification of this function, the numerical distance w is a direct input. This is the only use of the None
    type for the other inputs.

    References
    ----------
    .. [1] T. F. W. Embleton, J. E. Piercy, and G. A. Daigle, ‘Effective flow resistivity of ground surfaces determined
        by acoustical measurements’, The Journal of the Acoustical Society of America, vol. 74, no. 4, pp. 1239–1244,
        Oct. 1983, doi: 10.1121/1.390029.
    .. [2] C. I. Chessell, ‘Propagation of noise along a finite impedance boundary’,
        The Journal of the Acoustical Society of America, vol. 62, no. 4, pp. 825–834, Oct. 1977, doi: 10.1121/1.381603.

    """
    if w is None:
        # Compute the numerical distance w (Eq. 12 in [2]_).
        w = .5 * 1j * (2 * np.pi * frequency / c) * r2 * ((np.sin(theta) + (1 / impedance)) ** 2)
        w = w / (1 + (np.sin(theta) / impedance))
    # Initialise the spherical wave factor.
    fw = np.zeros(w.shape, dtype=complex)
    # Filter out certain values of the numerical distance to avoid overflows and divide-by-zeros.
    fltr = np.abs(np.real(w)) < 26.5 ** 2

    # Splitting the equation (Eq. 3 in [1]_) over two lines to isolate the error function.
    fw[fltr] = 1j * np.sqrt(np.pi * w[fltr]) * np.exp(-w[fltr])
    fw[fltr] = 1 + fw[fltr] * sps.erfc(-1j * np.sqrt(w[fltr]))

    return fw


def coherence_factor(frequency: np.ndarray,
                     src_z: np.ndarray,
                     rec_z: float,
                     direct_distance: np.ndarray,
                     turbulence_scale: float,
                     refraction_index: float,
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
    delta = direct_distance / ((2 * np.pi * frequency / c) * turbulence_scale ** 2)
    omega = np.sqrt(1 + 1 / (delta ** 2)) - 1

    # Common factor in I1 (Eq. 14 [1]_) and I2 (Eq. 15 [1]_).
    factc = np.sqrt(np.pi) * refraction_index * direct_distance * turbulence_scale * (2 * np.pi * frequency / c) ** 2

    ## Terms in the second half of Eq. 15 [1]_.
    # Common term between the terms.
    termc = delta * np.sqrt(2 * omega)
    # Fraction before the brackets.
    fact1 = 1 / ((omega + 1) * np.sqrt(8 * omega) * delta ** 2)
    # Log term between the brackets.
    term1 = (delta * omega / 2) * np.log((1 + termc) / (1 - termc))
    # Arctan terms between the brackets.
    term2 = np.atan2(delta * omega, 1 - termc) + np.atan2(delta * omega, 1 + termc)

    # Eq. 12 [1]_, were I1 = factc, and I2 = factc * fact1 * (term1 + term2).
    sigma_t2 = .5 * factc * (1 + fact1 * (term1 + term2))

    # Eq. 10 [2]_.
    h = 1 / (.5 * (1 / np.abs(src_z) + 1 / np.abs(rec_z)))
    # Eq. 9 [2]_.
    rho = np.sqrt(np.pi) * turbulence_scale * sps.erf(h / turbulence_scale) / (2 * h)

    return np.exp(-sigma_t2 * (1 - rho))


def propagation_single(frequency: np.ndarray,
                       sigma_e: float,
                       src_xyz: tuple[np.ndarray, np.ndarray, np.ndarray],
                       rec_xyz: tuple[float, float, float],
                       coherence_loss: tuple[float, float] | Literal[0, 1] = 1,
                       atmosphere: tuple[float, float, float] | Literal[0] = 0,
                       reflect_factor: np.ndarray | Literal[1] = 1,
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,]:
    """
    Calculation of the acoustic propagation effects (given the ground is at z=0 m) for multiple source-receiver pairs.

    Implementation of the model by Embleton, Piercy and Daigle [1]_, using the single-parameter impedance model by
    Delany and Bazley [2]_. Some equations for the spherical wave corrections are taken from Chessell [3]_.
    The coherence loss in the turbulent atmosphere is modelled with the approach by Daigle [4]_ with a reciprocal factor
    by Arntzen and Simons [5]_.
    Atmospheric absorption is accounted for with the model by Bass et al. [5]_, [6]_ (similar to ISO model), separately
    applied to the direct and reflected propagation paths.

    Parameters
    ----------
    frequency: np.ndarray
        1d numpy array of frequencies at which to calculate the ground reflection coefficient(s) (Hz)
    sigma_e: float
        Effective flow resitivity of surface (kPa s / m2). Value should be >0.
        Setting this parameter to -1 creates a perfect reflection, while setting it to 0 removes all reflections.
    src_xyz: tuple[np.ndarray, np.ndarray, np.ndarray]
        Three Nd numpy arrays containing the coordinates of the source locations (x, y, z) (m)
        The shapes of these arrays should match exactly!
    rec_xyz: tuple[int | float | np.number, int | float | np.number, int | float | np.number]
        Tuple containing the coordinate of the receiver location (x, y, z) (m)
    coherence_loss: tuple[int | float | np.number, int | float | np.number] | Literal[0, 1], optional (default = 1)
        Parameter to set the coherence loss modelling to account for the turbulent atmosphere. There are three options:
          1) Tuple defining the fluctuating index of refraction of the turbulence, and the outer scale of turbulence (m).
            These parameters are used to calculate the turbulence coherence loss factor T and reciprocate factor R.
          2) Integer 0: applies full coherence loss (T=0) to the ground effect. Effectively reduces the ground effect to
            p / p0 = 1 / r1 + |Q| / r2
          3) Integer 1: no coherence loss is modelled (T=1). Models the ground effect as
            p / p0 = exp(ikr1) / r1 + Q exp(ikr2) / r2
    atmosphere: tuple[float, float, float] | Literal[0], optional (default = 0)
        Defines the global atmospheric conditions: freestream relative humidity (%), air pressure (Pa), and air temperature (K).
        Setting this parameter to 0 ignores the atmospheric absorption effect in the propagation model.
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
    .. [3] C. I. Chessell, ‘Propagation of noise along a finite impedance boundary’,
        The Journal of the Acoustical Society of America, vol. 62, no. 4, pp. 825–834, Oct. 1977, doi: 10.1121/1.381603.
    .. [4] G. A. Daigle, ‘Effects of atmospheric turbulence on the interference of sound waves above a finite impedance
        boundary’, The Journal of the Acoustical Society of America, vol. 65, no. 1, pp. 45–49, Jan. 1979,
        doi: 10.1121/1.382265.
    .. [5] M. Arntzen and D. G. Simons, ‘Ground Reflection with Turbulence Induced Coherence Loss in Flyover
        Auralization’, International Journal of Aeroacoustics, vol. 13, no. 5–6, pp. 449–462, Oct. 2014,
        doi: 10.1260/1475-472X.13.5-6.449.
    .. [6] H. E. Bass, L. C. Sutherland, and A. J. Zuckerwar, ‘Atmospheric absorption of sound: Update’,
        The Journal of the Acoustical Society of America, vol. 88, no. 4, pp. 2019–2021, Oct. 1990,
        doi: 10.1121/1.400176.
    .. [7] H. E. Bass, L. C. Sutherland, A. J. Zuckerwar, D. T. Blackstock, and D. M. Hester, ‘Atmospheric absorption
        of sound: Further developments’, The Journal of the Acoustical Society of America, vol. 97, no. 1, pp. 680–683,
        Jan. 1995, doi: 10.1121/1.412989.

    """
    # Make sure the input coordinates have enough values.
    if len(src_xyz) != 3:
        raise ValueError(f'Parameter src_xyz must contain exactly 3 arrays. Got {len(src_xyz)} elements.')
    elif (src_xyz[0].shape != src_xyz[1].shape) | (src_xyz[0].shape != src_xyz[2].shape) | (src_xyz[1].shape != src_xyz[2].shape):
        raise ValueError(f'All arrays in src_xyz must have the same shape: got shapes '
                         f'({src_xyz[0].shape}, {src_xyz[1].shape}, {src_xyz[2].shape}).'
                         )

    if len(rec_xyz) != 3:
        raise ValueError(f'Parameter rec_xyz must have exactly 3 elements. Got {len(rec_xyz)} elements.')

    if np.any(np.sign(src_xyz[2]) != np.sign(rec_xyz[2])) and not rec_xyz[2] == 0.:
        raise ValueError(f'Source and receiver z-coordinate should have the same sign, since the ground reflection '
                         f'function assumes the ground is at z=0 m.'
                         )

    base_shape = src_xyz[0].shape

    # Calculate various distances between source(s) and receiver.
    rg = np.sqrt((rec_xyz[0] - src_xyz[0]) ** 2 + (rec_xyz[1] - src_xyz[1]) ** 2)
    r1 = np.sqrt(rg ** 2 + (rec_xyz[2] - src_xyz[2]) ** 2)
    r2 = np.sqrt(rg ** 2 + (rec_xyz[2] + src_xyz[2]) ** 2)

    # Calculate the grazing angle(s).
    theta = np.arctan2(np.abs(rec_xyz[2] + src_xyz[2]), rg).reshape((*base_shape, 1))
    # Reshape the distance arrays.
    rg = rg.reshape((*base_shape, 1))
    r1 = r1.reshape((*base_shape, 1))
    r2 = r2.reshape((*base_shape, 1))

    # Filter frequency and reshape to the full array.
    frequency = frequency[frequency > 0].reshape((theta.ndim - 1) * [1, ] + [-1, ])
    # Fill all dimensions with the same frequency array.
    for axis in range(frequency.ndim - 1):
        frequency = np.repeat(frequency, theta.shape[axis], axis=axis)

    # Calculate the ground reflection factor Q.
    if sigma_e > 0.:
        # Determine the ground impedance [2]_.
        z_n = 1 + 9.08 * (sigma_e / frequency) ** .75 - 1j * 11.9 * (sigma_e / frequency) ** .73
        # Calculate the plane wave reflection factor Rp (Eq. 4 in [3]_, where Zn = Z2 / Z1)
        r_p = (z_n * np.sin(theta) - 1) / (z_n * np.sin(theta) + 1)
        # Q = Rp + (1-Rp)*F(w).
        q = r_p + (1 - r_p) * spherical_wave_correction(frequency, z_n, r2, theta)
    elif sigma_e == -1:
        q = 1.
    elif sigma_e == 0:
        q = 0
    # Raise Exception if for invalid input values.
    else:
        raise ValueError(f'Unexpected value for parameter sigma_e. Expected a float larger than 0 or equal to -1, got {sigma_e}.')

    # Calculate the atmospheric absorption factor alpha [6]_, [7]_.
    if isinstance(atmosphere, tuple):
        atmosphere = atmospheric_absorption(frequency, *atmosphere)
    # Raise Exception for invalid input values.
    elif atmosphere != 0:
        raise TypeError(f'Unexpected type for parameter atmosphere. Expected tuple[float, float] or Literal[0], got {type(atmosphere)}.')

    # Coherence loss model by Daigle [ Arntzen [3]_.
    if isinstance(coherence_loss, tuple):
        coherence_loss = coherence_factor(frequency, src_xyz[2], rec_xyz[2], r1, coherence_loss[0], coherence_loss[1], )
        reciprocal_factor = np.sqrt(np.abs(q) ** 2 + 2 * np.abs(q) * coherence_loss + 1)
        reciprocal_factor = reciprocal_factor - np.abs(q) * coherence_loss
    # Specific exceptions for T=1 and T=0.
    elif coherence_loss == 0:
        reciprocal_factor = np.sqrt(r1 ** 2 * np.abs(q) ** 2 / r2 ** 2 + 1)
    elif coherence_loss == 1:
        reciprocal_factor = 1
    # Raise Exception for invalid input values.
    else:
        raise TypeError(f'Unexpected type for parameter coherence_loss. Expected tuple[float, float] or Literal[0, 1], got {type(coherence_loss)}')

    # Save memory by removing unused arrays.
    del src_xyz
    del rec_xyz
    del rg
    del theta
    del z_n

    # Calculate the two terms of Eq. 3.15 in [1].
    # Ignoring the 1/r factors, since that effectively represents the spherical spreading.
    direct_term = reciprocal_factor * np.exp((1j * (2 * np.pi * frequency / c) - atmosphere / 2) * r1)
    reflect_term = reflect_factor * coherence_loss * q * np.exp((1j * (2 * np.pi * frequency / c) - atmosphere / 2) * r2)

    # Save memory by removing unused arrays.
    del frequency

    # Return the terms and distances. This way the atmospheric absorption can be added
    return direct_term, reflect_term, r1, r2


def propagation_multiple(frequency: np.ndarray,
                         sigma_e: int | float | np.number,
                         src_xyz: tuple[np.ndarray, np.ndarray, np.ndarray],
                         rec_xyz: tuple[float, float, float],
                         pressure_distribution: np.ndarray,
                         coherence_loss: tuple[float, float] | Literal[0, 1] = 1,
                         atmosphere: tuple[float, float, float] | Literal[0] = 0,
                         reflect_factor: np.ndarray | Literal[1] = 1,
                         ) -> tuple[np.ndarray, np.ndarray]:
    """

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
    pressure_distribution: np.ndarray
        Nd numpy array defining the pressure distribution of the sources defined by src_xyz. The shape of this array
        must exactly match the shape of the coordinate arrays.
    coherence_loss: tuple[int | float | np.number, int | float | np.number] | Literal[0, 1], optional (default = 1)
        Parameter to set the coherence loss modelling to account for the turbulent atmosphere. There are three options:
          1) Tuple defining the outer scale of turbulence (m), and fluctuating index of refraction of the turbulence.
            These parameters are used to calculate the turbulence coherence loss factor T and reciprocate factor R,
            as defined by Arntzen and Simons [3]_.
          2) Integer 0: applies full coherence loss (T=0) to the ground effect. Effectively reduces the ground effect to
            p / p0 = 1 / r1 + |Q| / r2
          3) Integer 1: no coherence loss is modelled (T=1). Models the ground effect as
            p / p0 = exp(ikr1) / r1 + Q exp(ikr2) / r2
    atmosphere: tuple[float, float, float] | Literal[0], optional (default = 0)
        Defines the global atmospheric conditions: freestream relative humidity (%), air pressure (Pa), and air temperature (K).
        Setting this parameter to 0 ignores the atmospheric absorption effect in the propagation model.
    reflect_factor: np.ndarray | Literal[1], optional (default = 1)
        (N+1)d numpy array containing correction factor(s) to add to the reflected signal. The correction factors
        are applied to the reflection factor Q. The first axes correspond to the axes of the src_xyz arrays, the last
        axis corresponds to the frequency array.

    Returns
    -------
    1d numpy array with the total propagation effect at the receiver, summed over all sources.
    1d numpy array with the spherical spreading effect at the receiver, summed over all sources.

    """
    p1, p2, r1, r2 = propagation_single(frequency, sigma_e, src_xyz, rec_xyz,
                                        coherence_loss, atmosphere, reflect_factor
                                        )

    sum_axes = tuple(range(src_xyz[0].ndim))

    p_p0 = np.sum(np.abs(pressure_distribution.reshape((*src_xyz[0].shape, -1)) * (p1 / r1 + p2 / r2)) ** 2,
                  axis=sum_axes,
                  )
    ps_p0 = np.sum(np.abs(pressure_distribution.reshape((*src_xyz[0].shape, -1)) / r1) ** 2,
                   axis=sum_axes,
                   )

    return p_p0, ps_p0

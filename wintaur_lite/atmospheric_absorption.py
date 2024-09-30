"""Module with the functions for the atmospheric absorption model.
Implementation of the ISO 9613-1 model [1]_, after Bass et al. [2]_.

References
----------
.. [1] International Organisation for Standardisation (ISO), ‘Acoustics -
    Attenuation of sound during propagation outdoors - Part 1: Calculation of the absorption of
    sound by the atmosphere’, International Standard ISO 9613-1, Aug. 1993.
.. [2] Bass, H. E., Sutherland, L. C., Zuckerwar, A. J., Blackstock, D. T., & Hester, D. M. (1995).
    Atmospheric absorption of sound: Further developments. The Journal of the Acoustical Society of America, 97(1),
    680–683. doi: 10.1121/1.412989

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


__all__ = ['atm_absorption', 'atm_alpha', ]


def oxygen_resonance_frequency(humidity_abs: int | float | np.number,
                               pressure: int | float | np.number,
                               p_0: int | float | np.number = 101325.,
                               ) -> float | np.floating:
    """
    Equation for the sound resonance frequency of oxygen atoms (Eq. 4 in [1]_).

    Parameters
    ----------
    humidity_abs: int | float | numpy.number
        Absolute humidity (%)
    pressure: int | float | numpy.number
        Air pressure (Pa)
    p_0: int | float | numpy.number
        Optional overwrite of the reference pressure defining 1 atmosphere (Pa)

    Returns
    -------
    Number representing the resonance frequency of Oxygen atoms at the given input conditions.

    References
    ----------
    .. [1] Bass, H. E., Sutherland, L. C., Zuckerwar, A. J., Blackstock, D. T., & Hester, D. M. (1995).
        Atmospheric absorption of sound: Further developments. The Journal of the Acoustical Society of America, 97(1),
        680–683. doi: 10.1121/1.412989
    """
    return (pressure / p_0) * (24. + 4.04e4 * humidity_abs * (.02 + humidity_abs) / (.391 + humidity_abs))


def nitrogen_resonance_frequency(humidity_abs: int | float | np.number,
                                 pressure: int | float | np.number,
                                 temperature: int | float | np.number,
                                 p_0: int | float | np.number = 101325.,
                                 t_0: int | float | np.number = 293.15,
                                 ) -> float | np.floating:
    """
    Equation for the sound resonance frequency of nitrogen atoms (Eq. 5 in [1]_).

    Parameters
    ----------
    humidity_abs: int | float | numpy.number
        Absolute humidity (%)
    pressure: int | float | numpy.number
        Air pressure (Pa)
    temperature: int | float | numpy.number
        Air temperature (K)
    p_0: int | float | numpy.number
        Optional overwrite of the reference pressure defining 1 atmosphere (Pa)
    t_0: int | float | numpy.number
        Optional overwrite of the reference temperature (K)

    Returns
    -------
    Number representing the resonance frequency of Nitrogen atoms at the given input conditions.

    References
    ----------
    .. [1] Bass, H. E., Sutherland, L. C., Zuckerwar, A. J., Blackstock, D. T., & Hester, D. M. (1995).
        Atmospheric absorption of sound: Further developments. The Journal of the Acoustical Society of America, 97(1),
        680–683. doi: 10.1121/1.412989
    """
    f1 = (pressure / p_0) * ((t_0 / temperature) ** .5)
    f2 = (9. + 280. * humidity_abs * np.exp(-4.17 * ((t_0 / temperature) ** (1 / 3) - 1)))
    return f1 * f2


def water_vapour_saturation_pressure(temperature: int | float | np.number,
                                     ) -> float | np.floating:
    """
    Equation for the water vapour saturation pressure (Eq. 2 in [1]_).

    Parameters
    ----------
    temperature: int | float | numpy.number
        Air temperature (K)

    Returns
    -------
    Number representing the water vapour pressure at the given input conditions.

    References
    ----------
    .. [1] Bass, H. E., Sutherland, L. C., Zuckerwar, A. J., Blackstock, D. T., & Hester, D. M. (1995).
        Atmospheric absorption of sound: Further developments. The Journal of the Acoustical Society of America, 97(1),
        680–683. doi: 10.1121/1.412989
    """
    return 101325 * 10 ** (-6.8346 * (273.16 / temperature) ** 1.261 + 4.6151)


def atm_alpha(frequency: int | float | np.number | np.ndarray,
              humidity: int | float | np.number,
              pressure: int | float | np.number,
              temperature: int | float | np.number,
              ) -> float | np.floating | np.ndarray:
    """
    Equation to determine the atmospheric absorption coefficient alpha (Eq. 3 in [1]_).

    Parameters
    ----------
    frequency: int | float | numpy.number | numpy.ndarray
        Frequency or array of frequencies to calculate absorption coefficient at (Hz)
    humidity: int | float | numpy.number
        Relative humidity (%)
    pressure: int | float | numpy.number
        Air pressure (Pa)
    temperature: int | float | numpy.number
        Air temperature (K)

    Returns
    -------
    The atmospheric absorption coefficient(s) at the given input conditions, in the same form as the input frequencies.

    References
    ----------
    .. [1] Bass, H. E., Sutherland, L. C., Zuckerwar, A. J., Blackstock, D. T., & Hester, D. M. (1995).
        Atmospheric absorption of sound: Further developments. The Journal of the Acoustical Society of America, 97(1),
        680–683. doi: 10.1121/1.412989
    """
    # Reference pressure and temperature to calculate the atmospheric absorption
    p_0 = 101325.
    t_0 = 293.15
    # Determine saturation pressure
    p_sat = water_vapour_saturation_pressure(temperature)
    # Determine absolute humidity from relative
    humidity_abs = humidity * p_sat / pressure
    # Determine gas resonance frequencies
    f_rn = nitrogen_resonance_frequency(humidity_abs, pressure, temperature, p_0, t_0)
    f_ro = oxygen_resonance_frequency(humidity_abs, pressure, p_0)
    # Determine the individual terms of the absorption coefficient
    term_1 = 1.84e-11 / ((pressure / p_0) * (t_0 / temperature) ** .5)
    term_2 = .1068 * np.exp(-3352 / temperature) * f_rn / (frequency ** 2 + f_rn ** 2)
    term_3 = .01278 * np.exp(-2239.1 / temperature) * f_ro / (frequency ** 2 + f_ro ** 2)
    # Return the absorption coefficient
    return (term_1 + (term_2 + term_3) * (t_0 / temperature) ** 2.5) * frequency ** 2


def atm_absorption(frequency: int | float | np.number | np.ndarray,
                   humidity: int | float | np.number,
                   pressure: int | float | np.number,
                   temperature: int | float | np.number,
                   distance: int | float | np.number,
                   ) -> float | np.floating | np.ndarray:
    """
    Calculate the atmospheric absorption factor e^(-alpha * s / 2) for the given frequencies, atmospheric conditions
    and propagation distance.

    Parameters
    ----------
    frequency: int | float | numpy.number | numpy.ndarray
        Frequency or array of frequencies to calculate atmospheric absorption at (Hz)
    humidity: int | float | numpy.number
        Relative humidity (%)
    pressure: int | float | numpy.number
        Air pressure (Pa)
    temperature: int | float | numpy.number
        Air temperature (K)
    distance: int | float | np.number
        Distance over which to calculate the atmospheric absorption factor.

    Returns
    -------
    The atmospheric absorption factor(s) at the given input conditions, in the same form as the input frequencies.

    """
    alpha = atm_alpha(frequency, humidity, pressure, temperature)

    return np.exp(-alpha * distance / 2.)

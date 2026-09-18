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

import numpy as np


__all__ = ['atm_absorption', 'atm_alpha', ]


def atm_alpha(frequency: np.ndarray,
              humidity: int | float | np.number,
              pressure: int | float | np.number,
              temperature: int | float | np.number,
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


def atm_absorption(frequency: np.ndarray,
                   humidity: int | float | np.number,
                   pressure: int | float | np.number,
                   temperature: int | float | np.number,
                   distance: int | float | np.number,
                   ) -> np.ndarray:
    """
    Calculate the atmospheric absorption factor e^(-alpha * s / 2) (Eq. 4.5 in [1]_) for the given frequencies,
    atmospheric conditions and propagation distance.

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
        Distance over which to calculate the atmospheric absorption factor (m).

    Returns
    -------
    The atmospheric absorption factor(s) at the given input conditions, in the same form as the input frequencies.

    References
    ----------
    .. [1] K. Attenborough, ‘Sound Propagation in the Atmosphere’, in Springer Handbook of Acoustics, 2nd edn,
        T. D. Rossing, Ed., New York, NY, USA: Springer New York, 2015, pp. 117–155. doi: 10.1007/978-1-4939-0755-7_4.

    """
    alpha = atm_alpha(frequency, humidity, pressure, temperature)

    return np.exp(-alpha * distance / 2.)

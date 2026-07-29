"""Module containing physical constants required by other parts of the code.

Attributes
----------
p_ref: float
    Reference pressure for sound waves (Pa).
c: float
    Speed of sound at 20 degrees Celsius (m/s).
g: float
    Earth mean gravitational acceleration (m/s^2).
r_air: float
    Specific gas constant for air (J/kgK).
t_0: float
    Zero degrees Celsius in kelvin (K)
gamma_air: float
    Specific gas constant for air (-).

sigma_e_dict: dict[str: float]
    Dictionary with some reference values for the effective flow resitivity of different materials
    (based on Table 2 in [1]_).

References
----------
.. [1] L. C. Sutherland and G. A. Daigle, ‘Atmospheric Sound Propagation’, in Encyclopedia of Acoustics,
    John Wiley & Sons, Ltd, 1997, pp. 341–365. doi: 10.1002/9780470172513.ch32.

"""

# Copyright 2025 Josephine Pockelé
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

p_ref = 2e-5        # Sound reference pressure (Pa)
g = 9.80665         # Gravity (m/s2)
r_air = 287.        # Specific gas constant for air (J/kgK)
t_0 = 273.15        # Zero Celsius in kelvin (K)
gamma_air = 1.4     # Specific heat ratio of air (-)
c = (gamma_air * r_air * (t_0 + 20)) ** .5  # Speed of Sound at 20 degrees Celsius (m/s)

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

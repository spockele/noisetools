""" Code for the verification of the ground effect module.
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
import matplotlib.pyplot as plt

import wintaur_lite.ground_reflection as wtl_gr


w_real, w_imag = np.linspace(-1e3, 1e3, 2001), np.linspace(-1e5, 1e5, 2001)
w_real_grd, w_imag_grd = np.meshgrid(w_real, w_imag)

w_grd = w_real_grd + 1j * w_imag_grd

sph_wave = wtl_gr.spherical_wave_correction(w_grd)
# sph_wave = wtl_gr.spherical_wave_correction(w_grd, filter_ver=False)

plt.figure('Magnitude')
cmesh = plt.pcolormesh(w_real_grd, w_imag_grd, np.log10(np.abs(sph_wave) + 1e-15), vmin=-15, vmax=15)
plt.colorbar(cmesh)
plt.xlabel('Re{w}')
plt.ylabel('Im{w}')

plt.figure('Angle')
cmesh = plt.pcolormesh(w_real_grd, w_imag_grd, np.angle(sph_wave), cmap='coolwarm')
plt.colorbar(cmesh)
plt.xlabel('Re{w}')
plt.ylabel('Im{w}')

plt.show()

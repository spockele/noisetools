import numpy as np
import matplotlib.pyplot as plt

import wintaur_lite.ground_reflection as wtl_gr


w_real, w_imag = np.linspace(-50, 50, 501), np.linspace(-50, 50, 501)
w_real_grd, w_imag_grd = np.meshgrid(w_real, w_imag)

plt.figure('Magnitude')
sph_wave = wtl_gr.spherical_wave_correction(w_real_grd + 1j * w_imag_grd)
cmesh = plt.pcolormesh(w_real_grd, w_imag_grd, np.log10(np.abs(sph_wave)))
plt.colorbar(cmesh)

plt.figure('Angle')
sph_wave = wtl_gr.spherical_wave_correction(w_real_grd + 1j * w_imag_grd)
cmesh = plt.pcolormesh(w_real_grd, w_imag_grd, np.angle(sph_wave), cmap='coolwarm')
plt.colorbar(cmesh)

plt.show()

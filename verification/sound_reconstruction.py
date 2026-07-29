"""Verification scripts for the sound reconstruction module of WinTAur Lite.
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

from wintaur_lite.sound_reconstruction import *
import matplotlib.pyplot as plt
import scipy.signal as spsig
import pandas as pd
import numpy as np
import time
import os

from noisetools.sound_levels import ospl_t, t_out

# Set the plot font to Times
plt.rcParams['font.family'] = 'Times New Roman'
# Get the viridis colormap
viridis = plt.get_cmap('viridis')


def verify_broadband_synthesis():
    """
    Verification plots of the broadband synthesis function.
    """
    # Set up the sampling frequency and the analysis stft.
    fs = 48e3
    stft = spsig.ShortTimeFFT.from_window('hann', fs, fft_mode='onesided', scale_to='psd',
                                          nperseg=4800, noverlap=4800 // 2,
                                          )
    # Define the dB range for the colormap
    vmin, vmax = -15, 35
    dpi = 200

    if not os.path.exists(os.path.join('verification', 'sound_reconstruction_plots')):
        os.mkdir(os.path.join('verification', 'sound_reconstruction_plots'))

    # Loop over the eight microphone positions.
    for obs in range(8):
        # Loop over the Blades of the turbine.
        for blade in ('All', 'Blade 1', 'Blade 2', 'Blade 3'):
            for turbine in ('ntk', 'nrel'):
                # Loop over the noise models.
                for model, ylim in {'All': (40, 80), 'TE': (20, 80), 'TI': (40, 80), 'ST': (0, 60)}.items():
                    t0 = time.time()
                    # Print the loop info to the terminal.
                    print(f'{turbine}, microphone {obs + 1}, {blade}, {model}')
                    fname = f'{turbine}_{obs + 1}_{blade.replace(" ", "-")}_{model}'
                    # Read the amplitude spectrogram from the csv file.
                    ampl = pd.read_csv(os.path.join('verification', 'sound_reconstruction_data', fname + '.csv'),
                                       index_col=0, header=0,
                                       )
                    ampl.columns = ampl.columns.astype(float)

                    # Plot the input spectrogram. (Uses pyplot.pcolor, since data is not regularly spaced.)
                    plt.figure(f'original {turbine} mic_{obs + 1} {blade} {model}', dpi=dpi)
                    # cmesh = plt.pcolormesh(t_plt, f_plt, 20 * np.log10(ampl.values / 2e-5), vmin=vmin, vmax=vmax)
                    cmesh = plt.pcolormesh(ampl.columns, ampl.index, 20 * np.log10(ampl.values / 2e-5),
                                           vmin=vmin, vmax=vmax, shading='nearest',
                                           )
                    cbar = plt.colorbar(cmesh)
                    cbar.set_label('PSL (dB / Hz)')
                    plt.xlabel('t (s)')
                    plt.ylabel('f (Hz)')
                    plt.subplots_adjust(.12, .10, 1.0, .97, )

                    plt.savefig(os.path.join('verification', 'sound_reconstruction_plots', 'in_' + fname + '.jpg'))
                    print(f'\tInput spectrogram plotted ({round(time.time() - t0, 2)} s)')
                    t0 = time.time()

                    # Synthesise a broadband signal from the input spectrogram.
                    sig = broadband_synthesis(ampl, overlap=3, fs=fs)
                    print(f'\tSignal reconstructed ({round(time.time() - t0, 2)} s)')
                    t0 = time.time()

                    # Determine the spectrogram of this synthetic signal.
                    spg = np.abs(stft.stft(sig, ))

                    # Plot the synthetic signal's spectrogram. (Uses pyplot.pcolormesh, since data is regularly spaced.)
                    plt.figure(f'reconstructed {turbine} mic_{obs + 1} {blade} {model}', dpi=dpi)
                    # cmesh = plt.pcolormesh(t_plt, f_plt, 20 * np.log10(spg / 2e-5), vmin=vmin, vmax=vmax)
                    cmesh = plt.pcolormesh(stft.t(sig.size), stft.f, 20 * np.log10(spg / 2e-5),
                                           vmin=vmin, vmax=vmax, shading='nearest',
                                           )
                    cbar = plt.colorbar(cmesh)
                    cbar.set_label('PSL (dB / Hz)')
                    plt.xlabel('t (s)')
                    plt.ylabel('f (Hz)')
                    plt.subplots_adjust(.12, .10, 1.0, .97, )

                    plt.savefig(os.path.join('verification', 'sound_reconstruction_plots', 'out_' + fname + '.jpg'))
                    print(f'\tOutput spectrogram plotted ({round(time.time() - t0, 2)} s)')
                    t0 = time.time()

                    plt.figure(f'signal {turbine} mic_{obs + 1} {blade} {model}', dpi=dpi)
                    # Plot the frequency integral of the input spectrogram (OSPL(t))
                    ampl_ospl = 10 * np.log10(np.trapezoid(ampl.values**2, ampl.index, axis=0) / 2e-5**2)
                    plt.plot(ampl.columns, ampl_ospl, label='Input spectrogram (frequency integral)',
                             color=viridis(.1), alpha=0.5
                             )

                    t = t_out(sig.size, fs, .2, complete=False, centered=True)
                    ospl = ospl_t(sig, fs, None, .2, complete=False, )
                    # Plot the OSPL(t) of the synthetic signal.
                    plt.plot(t, ospl,
                             label='Reconstructed signal (time integral)',
                             color=viridis(.8), alpha=0.5
                             )
                    # Make the plot look nice :)
                    plt.grid()
                    plt.legend(loc='lower right')
                    plt.ylim(*ylim)
                    plt.xlabel('t (s)')
                    plt.ylabel('OSPL(t) (dB)')
                    plt.subplots_adjust(.09, .09, .97, .97, )

                    plt.savefig(os.path.join('verification', 'sound_reconstruction_plots', 'ospl_' + fname + '.jpg'))
                    print(f'\tOSPL plotted ({round(time.time() - t0, 2)} s)')

                    plt.close('all')


if __name__ == '__main__':
    verify_broadband_synthesis()

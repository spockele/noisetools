"""Module with the sound reconstruction methodologies of this auralisation code.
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
import pandas as pd
import scipy.signal as spsig
import matplotlib.pyplot as plt


__all__ = ['broadband_synthesis', ]


def broadband_synthesis(amplitude: pd.DataFrame | np.ndarray, f: np.ndarray = None, t: np.ndarray = None,
                        phase: str = 'random',
                        fs: int | float | np.number = 44.1e3,
                        window: str | tuple | float = 'hann',
                        overlap: int | np.integer = 2) -> tuple[np.ndarray, float]:
    """
    Synthesis function for the reconstruction of broadband noise signals from an amplitude spectrogram.
    Method based on Section 6.1 of [1]_ and Section 4.1 of [2]_.

    Parameters
    ----------
    amplitude: pd.DataFrame | np.ndarray
        2D array representing the amplitude spectrogram of the signal. This spectrogram should have a constant timestep.
        For pandas DataFrames, the column axis should be the time dimension, and the index axis should be frequency
        dimension. For a numpy array, the first axis should be the frequency dimension, while the second axis should
        be the time dimension.
    f, t:  np.ndarray, optional
        1D arrays with the frequency (Hz) and time (s) axes of the signal, respectively. Only required when 'amplitude'
        is a numpy array, or if the pandas DataFrame index and columns are not the frequency and time axes. Will always
        overwrite pandas DataFrame index and/or columns, if either is given.
    phase: str, optional (default='random')
        String to represent one of the built-in phase spectrogram generators:
            - 'zeros': zero phase for all frequencies.
            - 'random': uniformly distributed random phase for all frequencies (zero at f = fs / 2 and f = 0).
    fs: int | float | np.number, optional (default=44.1e3)
        Desired output sampling frequency of the signal in Hz.
    window: str | tuple | float, optional (default='hann')
        Parameters passed to `scipy.signal.get_window`.
        For windows with no parameters, it may be a string (e.g., ``'hann'``),
        for parametrized windows a tuple, (e.g., ``('gaussian', 2.)``) or a single float
        specifying the shape parameter of a kaiser window (i.e. ``4.``  and ``('kaiser', 4.)`` are equal.
        See `scipy.signal.get_window` for more details.
    overlap: int | np.integer, optional (default=2)
        Amount of overlap between the iSTFT grains. This value is used as a mulitplier of nperseg to determine how
        much the grains overlap. nperseg = overlap * nbase, and noverlap = (overlap - 1) * nbase.
        Here nbase = int(fs * delta_t) + 1, which is the required number of frequency point to achieve the desired
        sampling frequency, given the spectrogram timestep.

    Returns
    -------
    A 1D array containing the reconstructed broadband sound signal, and a float with the sampling frequency

    References
    ----------
    .. [1] J. S. Pockelé, `Auralisation of Modelled Wind Turbine Noise for Psychoacoustic Listening Experiments',
        Master Thesis, Delft University of Technology and Technical University of Denmark, Delft, Netherlands, 2023.
    .. [2] M. P. Allen, `Analysis and Synthesis of Aicraft Engine Fan Noise for Use in Psychoacoustic Studies',
        Master Thesis, Virginia Tech, Blacksburg, VA, USA, 2012.

    """
    if amplitude.ndim != 2:
        raise ValueError(f'Amplitude spectrogram array does not have 2 dimensions, as required for the iSTFT function.')
    if isinstance(amplitude, np.ndarray) and (f is None or t is None):
        raise SyntaxError("When 'amplitude' is given as a numpy array, the frequency and time axis must be defined.")
    elif (f is not None and t is not None) and amplitude.shape != (f.size, t.size):
        raise ValueError(f'Shape mismatch: the shape of the amplitude array does not match the time and frequency axes.'
                         f'Got {amplitude.shape} != ({f.size}, {t.size})')

    if not isinstance(amplitude, pd.DataFrame):
        amplitude = pd.DataFrame(amplitude, index=f, columns=t)
    else:
        if f is not None:
            amplitude.index = f
        if t is not None:
            amplitude.columns = t

    if overlap < 1:
        raise ValueError(f'overlap must be greater than or equal to 1.')

    nbase: int = int(fs * (amplitude.columns[1] - amplitude.columns[0])) + 1
    nperseg: int = overlap * nbase
    noverlap: int = nperseg - nbase

    stft = spsig.ShortTimeFFT.from_window(window, float(fs), nperseg, noverlap,
                                          fft_mode='onesided', scale_to='magnitude')
    corr = np.sqrt(np.sum(stft.win))

    amplitude_new = pd.DataFrame(index=stft.f, columns=amplitude.columns, )
    for column in amplitude.columns:
        amplitude_new[column] = np.interp(stft.f, amplitude.index, amplitude[column]) * corr

    if phase == 'zeros':
        phase = pd.DataFrame(np.zeros(amplitude_new.shape), index=amplitude_new.index, columns=amplitude_new.columns, )
    elif phase == 'random':
        phase = np.random.default_rng().uniform(0, 2 * np.pi, amplitude_new.size).reshape(amplitude_new.shape)
        phase = pd.DataFrame(phase, index=amplitude_new.index, columns=amplitude_new.columns, )
    else:
        raise NotImplementedError(f"The desired phase generation method is not recognised. "
                                  f"Got {phase}, but should be 'zeros' or 'random'.")

    spectrogram: pd.DataFrame = amplitude_new * np.exp(1j * phase)

    return stft.istft(spectrogram.values), float(fs)


if __name__ == '__main__':
    pass

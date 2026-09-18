"""Module with the sound reconstruction methodologies of this auralisation code.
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
import pandas as pd
import scipy.signal as spsig


__all__ = ['broadband_synthesis', 'broadband_stft', 'broadband_phase', 'broadband_interpolation', ]


def broadband_synthesis(amplitude: pd.DataFrame | np.ndarray,
                        delta_phase: pd.DataFrame | np.ndarray | None = None,
                        f: np.ndarray | None = None,
                        t: np.ndarray | None = None,
                        phase: str = 'random',
                        rng: np.random.Generator | None = None,
                        stft: spsig.ShortTimeFFT | None = None,
                        fs: int | float | np.number = 48e3,
                        window: str | tuple | float = 'hann',
                        overlap: int | np.integer = 2,
                        ) -> np.ndarray:
    """
    Synthesis function for the reconstruction of broadband noise signals from an amplitude spectrogram (Pa/Hz).
    Method based on Section 6.1 of [1]_ and Section 4.1 of [2]_.

    Parameters
    ----------
    amplitude: pd.DataFrame | np.ndarray
        2D array representing the amplitude spectrogram of the signal in units Pa/Hz. This spectrogram should have a
        constant timestep. For pandas DataFrames, the column axis should be the time dimension, and the index axis
        should be frequency dimension. For a numpy array, the first axis should be the frequency dimension, while the
        second axis should be the time dimension.
    delta_phase: pd.DataFrame | np.ndarray, optional
        2D array representing a phase shift spectrogram of the signal in radians. This phase spectrogram should have a
        constant timestep. For pandas DataFrames, the column axis should be the time dimension, and the index axis
        should be frequency dimension. For a numpy array, the first axis should be the frequency dimension, while the
        second axis should be the time dimension.
    f, t:  np.ndarray, optional
        1D arrays with the frequency (Hz) and time (s) axes of the signal, respectively. Only required when 'amplitude'
        is a numpy array, or if the pandas DataFrame index and columns are not the frequency and time axes. Will always
        overwrite pandas DataFrame index and/or columns, if either is given.
    phase: str, optional (default='random')
        String to represent one of the built-in phase spectrogram generators:
            - 'zeros': zero phase for all frequencies.
            - 'random': uniformly distributed random phase for all frequencies (zero at f = fs / 2 and f = 0).
    rng: numpy.random.Generator, optional
        Random number generator to generate phase under the phase='random' setting.
    stft: scipy.signal.ShortTimeFFT, optional
        STFT instance from scipy.signal to be used for reconstruction. In case it is provided, the parameters
        fs, window and overlap will be ignored. It is assumed the delta_t of the amplitude spectrogram and the given
        stft match.
    fs: int | float | np.number, optional (default=48e3)
        Desired output sampling frequency of the signal in Hz.
    window: str | tuple | float, optional (default='hann')
        Parameters passed to `scipy.signal.get_window`.
            - For windows with no parameters, it may be a string (e.g., ``'hann'``),
            - For parameterised windows a tuple, (e.g., ``('gaussian', 2.)``),
            - Or a single float specifying the shape parameter of a kaiser window
                (i.e. ``4.``  and ``('kaiser', 4.)`` are equal.
        See `scipy.signal.get_window` for more details.
    overlap: int | np.integer, optional (default=2)
        Amount of overlap between the iSTFT grains. This value is used as a mulitplier of nperseg to determine how
        much the grains will overlap. nperseg = overlap * nhop, and noverlap = (overlap - 1) * nhop.
        nhop = int(fs * delta_t) + 1, which is the required frequency hop size to achieve the desired sampling
        frequency, given the spectrogram timestep.

    Returns
    -------
    A 1D array containing the reconstructed broadband sound signal.

    References
    ----------
    .. [1] J. S. Pockelé, `Auralisation of Modelled Wind Turbine Noise for Psychoacoustic Listening Experiments',
        Master Thesis, Delft University of Technology and Technical University of Denmark, Delft, Netherlands, 2023.
    .. [2] M. P. Allen, `Analysis and Synthesis of Aicraft Engine Fan Noise for Use in Psychoacoustic Studies',
        Master Thesis, Virginia Tech, Blacksburg, VA, USA, 2012.

    """
    # Make sure the amplitude input is a 2D array.
    if amplitude.ndim != 2:
        raise ValueError(f'Amplitude spectrogram array does not have 2 dimensions, as required for the iSTFT function.')
    # Check that a given phase spectrogram matches the shape of the amplitude spectrogram.
    if delta_phase is not None and delta_phase.shape != amplitude.shape:
        raise ValueError(f'Shape mismatch: the shape of the amplitude array does not match the given phase shift array'
                         f'Got {amplitude.shape} != {delta_phase.shape}')
    # Check that a time and frequency array are given when required.
    if isinstance(amplitude, np.ndarray) and (f is None or t is None):
        raise SyntaxError("When 'amplitude' is given as a numpy array, the frequency and time axis must be defined.")
    # Check that they match the shape of the amplitude array.
    if f is not None and amplitude.shape[0] != f.size:
        raise ValueError(f'Shape mismatch: the shape of the amplitude array does not match the given frequency axis.'
                         f'Got {amplitude.shape[0]} != {f.size}')
    if t is not None and amplitude.shape[1] != t.size:
        raise ValueError(f'Shape mismatch: the shape of the amplitude array does not match the given time axis.'
                         f'Got {amplitude.shape[1]} != {t.size}')

    # Transform the amplitude array to a pandas DataFrame.
    if not isinstance(amplitude, pd.DataFrame):
        amplitude = pd.DataFrame(amplitude, index=f, columns=t)
    else:
        # Replace the index with the given frequency array.
        if f is not None:
            amplitude.index = f
        # Replace the index with the given time array.
        if t is not None:
            amplitude.columns = t

    # Overlap value should always be more than 1.
    if overlap < 1:
        raise ValueError(f'overlap must be greater than or equal to 1.')

    if stft is None:
        delta_t = amplitude.columns[1] - amplitude.columns[0]
        stft = broadband_stft(delta_t, fs, window, overlap)

    if amplitude.index.size != stft.f.size or not np.all(np.isclose(amplitude.index, stft.f, atol=1e-9)):
        amplitude_int = broadband_interpolation(amplitude ** 2, stft) ** .5
    else:
        amplitude_int = amplitude.copy(deep=True)

    phase = pd.DataFrame(broadband_phase(amplitude_int.shape, phase, rng),
                         index=amplitude_int.index, columns=amplitude_int.columns
                         )

    if delta_phase is not None:
        phase += delta_phase

    # Combine the phase and amplitude to form the final spectrogram for reconstruction
    spectrogram: pd.DataFrame = amplitude_int * np.exp(1j * phase)

    # Execute the iSTFT and return.
    return stft.istft(spectrogram.values)


def broadband_interpolation(amplitude: pd.DataFrame,
                            stft: spsig.ShortTimeFFT,
                            ) -> pd.DataFrame:
    """

    Parameters
    ----------
    amplitude: pd.DataFrame | np.ndarray
        2D array representing the amplitude spectrogram of the signal in units Pa/Hz. This spectrogram should have a
        constant timestep. For pandas DataFrames, the column axis should be the time dimension, and the index axis
        should be frequency dimension. For a numpy array, the first axis should be the frequency dimension, while the
        second axis should be the time dimension.
    stft: scipy.signal.ShortTimeFFT
        STFT instance from scipy.signal to be used for reconstruction. In case it is provided, the parameters
        fs, window and overlap will be ignored. It is assumed the delta_t of the amplitude spectrogram and the given
        stft match.

    Returns
    -------

    """
    # Initialise the interpolated amplitude DataFrame.
    amplitude_int = pd.DataFrame(index=stft.f, columns=amplitude.columns, )
    # Interpolate the amplitude spectrogram in the frequency axis.
    for column in amplitude.columns:
        amplitude_int[column] = np.interp(stft.f, amplitude.index, amplitude[column])

    return amplitude_int


def broadband_phase(shape: tuple[int, int],
                    phase: str = 'random',
                    rng: np.random.Generator | None = None,
                    ) -> np.ndarray:
    """

    Parameters
    ----------
    shape: tuple[int, int]
        Desired shape of the output array.
    phase: str, optional (default='random')
        String to represent one of the built-in phase spectrogram generators:
            - 'zeros': zero phase for all frequencies.
            - 'random': uniformly distributed random phase for all frequencies (zero at f = fs / 2 and f = 0).
    rng: numpy.random.Generator, optional
        Random number generator to generate phase under the phase='random' setting.

    Returns
    -------

    """
    # Add the desired phase to the spectrogram.
    if phase == 'zeros':
        phase = np.zeros(shape)
    elif phase == 'random':
        if rng is None:
            rng = np.random.default_rng(123456)
        # Start with a uniformly random selection in range [0, 1[.
        phase = rng.uniform(0, 1, shape[0] * shape[1]).reshape(shape)
        # Convert to range [-pi, pi[ to cover all possible phase values.
        phase = 2 * np.pi * phase - np.pi
    else:
        raise NotImplementedError(f"The desired phase generation method is not recognised. "
                                  f"Got {phase}, but should be 'zeros' or 'random'.")

    return phase


def broadband_stft(delta_t: int | float | np.number,
                   fs: int | float | np.number = 48e3,
                   window: str | tuple | float = 'hann',
                   overlap: int | np.integer = 2,
                   ) -> spsig.ShortTimeFFT:
    """

    Parameters
    ----------
    delta_t: int | float | np.number
        Timestep of the spectrogram that will be reconstructed.
    fs: int | float | np.number, optional (default=48e3)
        Desired output sampling frequency of the signal in Hz.
    window: str | tuple | float, optional (default='hann')
        Parameters passed to `scipy.signal.get_window`.
            - For windows with no parameters, it may be a string (e.g., ``'hann'``),
            - For parametrized windows a tuple, (e.g., ``('gaussian', 2.)``),
            - Or a single float specifying the shape parameter of a kaiser window
                (i.e. ``4.``  and ``('kaiser', 4.)`` are equal.
        See `scipy.signal.get_window` for more details.
    overlap: int | np.integer, optional (default=2)
        Amount of overlap between the iSTFT grains. This value is used as a mulitplier of nperseg to determine how
        much the grains will overlap. nperseg = overlap * nhop, and noverlap = (overlap - 1) * nhop.
        nhop = int(fs * delta_t) + 1, which is the required frequency hop size to achieve the desired sampling
        frequency, given the spectrogram timestep.

    Returns
    -------

    """
    # Calculate the required number of points in the frequency axis for proper reconstruction
    # to the desired sampling frequency.
    nhop: int = int(fs * delta_t) + 1
    nperseg: int = overlap * nhop
    noverlap: int = nperseg - nhop

    # Set up the ShortTimeFFT instance for the istft.
    return spsig.ShortTimeFFT.from_window(window, float(fs), nperseg, noverlap, fft_mode='onesided', scale_to='psd')


if __name__ == '__main__':
    pass

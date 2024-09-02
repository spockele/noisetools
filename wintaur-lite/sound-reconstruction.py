"""Module with the sound reconstruction methodologies of this auralisation code.
"""
import numpy as np
import pandas as pd
import scipy.signal as spsig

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


def broadband_synthesis(amplitude: pd.DataFrame | np.ndarray,
                        phase: pd.DataFrame | np.ndarray | str = 'random',
                        fs: int | float | np.number = 44.1e3,
                        window: str | tuple | float = 'hann',
                        overlap: int | np.integer = 2) -> np.ndarray:
    """
    Synthesis function for the reconstruction of broadband noise signals from an amplitude spectrogram.
    Method based on Section 6.1 of [1]_.

    Parameters
    ----------
    amplitude: pd.DataFrame | np.ndarray
        2D array representing the amplitude spectrogram of the signal.
    phase: pd.DataFrame | np.ndarray | str, optional (default='random')
        2D array representing the phase spectrogram of the signal.
        Can also be a string to represent one of the built-in phase spectrograms:
            - 'zeros': zero phase for all frequencies.
            - 'random': random phase for all frequencies (zero at f = fs / 2 and f = 0).
    fs: int | float | np.number
        Desired output sampling frequency of the signal. Must be interpretable as an integer.
        All values will be converted to build-in type int.
    window: str | tuple | float,
        Parameters passed to `get_window`.
        For windows with no parameters, it may be a string (e.g., ``'hann'``),
        for parametrized windows a tuple, (e.g., ``('gaussian', 2.)``) or a single float
        specifying the shape parameter of a kaiser window (i.e. ``4.``  and ``('kaiser', 4.)`` are equal.
        See `get_window` for more details.
    overlap: int | np.integer
        Amount of overlap between the iSTFT grains. This value is used as a mulitplier of nperseg to determine how
        much the grains overlap. nperseg = overlap * nbase, and noverlap = (overlap - 1) * nbase.
        Here nbase = int(fs * delta_t) + 1, which is the required number of frequency point to achieve the  desired
        sampling frequency, given the spectrogram timestep.

    References
    ----------
    .. [1] J. S. Pockelé, ‘Auralisation of Modelled Wind Turbine Noise for Psychoacoustic Listening Experiments’,
        Master Thesis, Delft University of Technology and Technical University of Denmark, Delft, Netherlands, 2023.
    """
    pass

"""Octave band related operations.
"""

# Copyright 2026 Josephine Pockelé
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import Iterable, Literal
import matplotlib.pyplot as plt
import scipy.signal as spsig
import pandas as pd
import numpy as np


g = 10 ** (3 / 10)

nominal_fm_3 = [25, 31.5, 40., 50., 63., 80., 100., 125., 160., 200.,
                250., 315., 400., 500., 630., 800., 1e3, 1.25e3, 1.6e3, 2e3,
                2.5e3, 3.15e3, 4e3, 5e3, 6.3e3, 8e3, 10e3, 12.5e3, 16e3, 20e3,
                ]
nominal_fm_1 = [31.5, 63., 125., 250., 500., 1e3, 2e3, 4e3, 8e3, 16e3,
                ]


class OctaveBand:
    """
    Class to handle operations with Octave bands. Compliant with the IEC 61260-1:2014 standard. [1]_

    Parameters
    ----------
    order: int, optional (default = 3)
        Order b of the octave bands. This will result in 1/b octave bands.
    band_range: tuple[int, int], optional
        Range of band numbers to use for this instance.
        Defaults to None, which results in:
         - Order == 1: bands -5 to 4 (incl.) to match IEC standard definition.
         - Order == 3: bands -16 to 13 (incl.) to match IEC standard definition.
         - Order != 1 or 3: a band range to cover frequencies from 22.387 Hz to 22.387 kHz.
    freq_range: tuple[float, float], optional
        Frequency range to cover with this OctaveBand instance. OctaveBand will select all bands that fully cover the
        given frequency range. The actual frequency range of the OctaveBand instance will be equal to or wider
        than the given range.

    Attributes
    ----------
    order: int
        Order b of the octave bands in this instance.
        This OctaveBand instance contains information about 1/b octave bands.
    f: pd.DataFrame
        DataFrame containing the frequency information of this OctaveBand object.
        Index contains the band numbers. Columns 'fm', 'f1', 'f2' contain the central, lower, and upper frequencies of
        the bands, respectively. 'df' defines the width of each band.

    References
    ----------
    .. [1] International Electrotechnical Commission (IEC), ‘Electroacoustics - Octave-band and fractional-octave-band
        filters - Part 1: Specifications’, Geneva, Switzerland, International Standard IEC 61260-1:2014, Feb. 2014.

    """
    def __init__(self,
                 order: int = 3,
                 band_range: tuple[int, int] | list[int] | None = None,
                 freq_range: tuple[float, float] | list[float] | None = None,
                 ) -> None:
        if band_range is None and freq_range is None:
            if order == 1:
                band_range = (-5, 4)
            elif order == 3:
                band_range = (-16, 13)
            else:
                freq_range = (22.387, 22387.)

        if band_range is None:
            band_range_0 = (2 * order * (np.log10(freq_range[0] / 1e3) / np.log10(g)) + 1) / 2
            band_range_1 = (2 * order * (np.log10(freq_range[1] / 1e3) / np.log10(g)) - 1) / 2
            band_range = (int(np.floor(band_range_0)), int(np.ceil(band_range_1)))

        bands = np.arange(band_range[0], band_range[1] + 1, dtype=int)

        self.order: int = order
        self.f = pd.DataFrame(index=pd.Index(bands, name='band', dtype=int),
                              columns=['f1', 'fm', 'f2', 'df'],
                              dtype=float
                              )

        self.f.loc[:, 'fm'] = 1e3 * g ** (self.f.index / order)
        self.f.loc[:, 'f1'] = self.f.loc[:, 'fm'] * g ** (-1 / (2 * order))
        self.f.loc[:, 'f2'] = self.f.loc[:, 'fm'] * g ** (1 / (2 * order))
        self.f.loc[:, 'df'] = self.f.loc[:, 'f2'] - self.f.loc[:, 'f1']

    def f_to_band(self,
                  f: np.ndarray | Iterable,
                  ) -> np.ndarray:
        """
        Convert an array of frequencies to their band numbers.

        Parameters
        ----------
        f: numpy.ndarray | Iterable
            Array-like object containing the frequencies (Hz) to convert to band numbers.

        Returns
        -------
        A numpy array containing the band numbers. Array will have same shape as the input array.

        """
        f: np.ndarray = np.array(f, dtype=float)
        bands = np.empty(f.shape, dtype=float)
        bands[:] = np.nan

        for _, band in enumerate(self.f.index):
            band_select = (self.f.loc[band, 'f1'] < f) & (f < self.f.loc[band, 'f2'])
            bands[band_select] = band

            bands[f == self.f.loc[band, 'f1']] = band - .5

        return bands.astype(int)

    def interp1d_to_narrowband(self,
                               f_interpolate: np.ndarray | Iterable,
                               f_octave: np.ndarray | Iterable,
                               dat_octave: np.ndarray | Iterable,
                               extrapolate: Literal['zero', 'constant', 'slope_to_zero'] = 'zero',
                               ) -> np.ndarray:
        """
        1D interpolation of an octave band spectrum to a narrowband spectrum, to constant values per band.
        Note: this function is designed to interpolate attenuation/amplification spectra.
        For interpolation from octave band dB data to narrowband dB/Hz data, convert dat_octave to dB/Hz beforehand.

        Parameters
        ----------
        f_interpolate: numpy.ndarray | Iterable
            Array-like object containing the frequencies (Hz) to interpolate the octave band data to.
        f_octave: numpy.ndarray | Iterable
            Array-like object containing frequencies (Hz) which represent the octave bands of the input data.
            These frequencies are converted to octave band numbers using OctaveBand.f_to_band(f_octave).
        dat_octave: numpy.ndarray | Iterable
            Array-like object containing the octave band data to be interpolated.
        extrapolate: str, Literal, optional (default = 'zero')
            Indicator for the extrapolation method to be used beyond f_octave and inside the range defined
            by OctaveBand.band_range. This option will fill bands beyond those defined by f_octave:
             - 'zero': with zeroes.
             - 'constant': with the extreme values.
             - 'slope_to_zero': with values linearly interpolated from the extreme values to zero at the edges of
                                the band range. This creates a 'staircase' in the bands outside f_octave.

        Returns
        -------
        Interpolated values.

        """
        f_interpolate: np.ndarray = np.array(f_interpolate)
        f_octave: np.ndarray = np.array(f_octave)
        dat_octave: np.ndarray = np.array(dat_octave)

        if f_interpolate.ndim > 1 or f_octave.ndim > 1 or dat_octave.ndim > 1:
            raise ValueError(f'This function only supports 1D interpolation to narrowband.')

        # Initialise a results array.
        result = np.zeros(f_interpolate.size, dtype=float)
        # Convert the octave band frequencies to band numbers.
        bands_octave = self.f_to_band(f_octave).astype(float)

        # slope_to_zero extrapolation mode.
        if extrapolate.lower() == 'slope_to_zero':
            # In case there are undefined bands in the input data in the low range:
            if bands_octave[0] > self.f.index[0]:
                # Add a zero point before the first band.
                bands_octave = np.append([self.f.index[0] - 1, ], bands_octave)
                dat_octave = np.append([0., ], dat_octave)
            # In case there are undefined bands in the input data in the high range:
            if bands_octave[-1] < self.f.index[-1]:
                # Add a zero point after the last band.
                bands_octave = np.append(bands_octave, self.f.index[-1] + 1)
                dat_octave = np.append(dat_octave, 0.)
            # Interpolate the input data.
            dat_intermediate = np.interp(self.f.index, bands_octave, dat_octave)

        # constant extrapolation mode.
        elif extrapolate.lower() == 'constant':
            # Just use the basic numpy 1d interpolation, because this has the desired extrapolation behaviour.
            dat_intermediate = np.interp(self.f.index, bands_octave, dat_octave)

        # zero extrapolation mode.
        elif extrapolate.lower() == 'zero':
            # Initialise the interpolated data array.
            dat_intermediate = np.zeros(self.f.index.size)
            # Define the non-zero area for interpolation.
            non_zero = (f_octave[0] <= self.f['f2']) & (self.f['f1'] <= f_octave[-1])
            # Interpolate the non-zero area linearly.
            dat_intermediate[non_zero] = np.interp(self.f.index[non_zero], bands_octave, dat_octave)

        # Complain about any other selected mode.
        else:
            raise ValueError(f"Unknown extrapolation method '{extrapolate}'. "
                             f"Select from ('zero', 'constant', 'slope_to_zero').")

        # TODO: check if this interpolation results in undesired behaviour in case there are two datapoints per band
        #       in f_octave and dat_octave. Hypothesis: no, because intermediate linear interpolation to self.f.index.
        for bi, band in enumerate(self.f.index):
            # Select the band based on the frequency.
            if not bi:
                band_select = f_interpolate < self.f.loc[band, 'f2']
            elif bi < len(self.f.index):
                band_select = (self.f.loc[band, 'f1'] <= f_interpolate) & (f_interpolate < self.f.loc[band, 'f2'])
            else:
                band_select = self.f.loc[band, 'f1'] <= f_interpolate
            # Add the data from this band to the result array.
            result[band_select] = dat_intermediate[bi]

        return result

    def band_filter(self,
                    band: int,
                    analog: bool = False,
                    output: str = 'ba',
                    fs: float = 51.2e3,
                    ):
        """
        Design of a Butterworth bandpass filter for one singular octave band.

        Parameters
        ----------
        band: int
            Band number to design the band filter for.
            NOTE: Only usable for bands with f2 below the sampling frequency.
        analog: bool, optional
            When True, return an analog filter, otherwise a digital filter is returned.
        output: str, optional
            Type of output: numerator/denominator (‘ba’), pole-zero (‘zpk’), or second-order sections (‘sos’).
            Default is ‘ba’ for backwards compatibility, but ‘sos’ should be used for general-purpose filtering.
        fs: float, optional
            The sampling frequency of the digital system. Defaults to 51.2 kHz.

        Returns
        -------
        b, a : numpy.ndarray, numpy.ndarray
            Numerator (b) and denominator (a) polynomials of the IIR filter. Only returned if output='ba'.
        z, p, k : numpy.ndarray, numpy.ndarray, float
            Zeros, poles, and system gain of the IIR filter transfer function. Only returned if output='zpk'.
        sos: numpy.ndarray
            Second-order sections representation of the IIR filter. Only returned if output='sos'.

        Notes
        -----
        This filter complies with the class 1 limits of IEC 61260-1:2014, Table 1 [1]_.

        References
        ----------
        .. [1] International Electrotechnical Commission (IEC), ‘Electroacoustics - Octave-band and fractional-octave-band
            filters - Part 1: Specifications’, Geneva, Switzerland, International Standard IEC 61260-1:2014, Feb. 2014.

        """
        f1, f2, fm = self.f.loc[band, ['f1', 'f2', 'fm']]

        # Set the bandstop limiting frequencies at G^1 edges.
        f2_bs = 1 + (g ** (1 / (2 * self.order)) - 1) / (g ** .5 - 1) * (g ** 1 - 1)
        f1_bs = 1 / f2_bs
        # Obtain the filter order and critical frequencies for a Butterworth bandpass filter that complies with IEC.
        order, wn = spsig.buttord([f1, f2], [fm * f1_bs, min(fm * f2_bs, fs/2)], 2., 70, fs=fs)
        # Return the requested Butterworth filter.
        return spsig.butter(order, wn, btype='bandpass', analog=analog, output=output, fs=fs)

    def filter_signal(self,
                      signal: np.ndarray,
                      fs: float | int,
                      band: int,
                      ) -> np.ndarray:
        """
        Apply band filter in the time domain.

        Parameters
        ----------
        signal: numpy.ndarray
            1D Array with the digital signal.
        fs: float | int
            The sampling frequency of the digital signal.
        band: int
            Band number to design the band filter for.
            NOTE: Only usable for bands with f2 below the sampling frequency.

        """
        band_sos = self.band_filter(band, output='sos', fs=fs)
        return spsig.sosfilt(band_sos, signal)


if __name__ == '__main__':
    fs_select = 51.2e3
    limit_table = pd.read_csv('noisetools/octave_band_limits.csv', index_col=0)
    plot_limit = (-1 <= limit_table.index) & (limit_table.index <= 1)

    limit_table = limit_table.loc[plot_limit]

    lth = limit_table.index.to_numpy() > 0
    ltl = limit_table.index.to_numpy() < 0

    for octave_select in (1, 3, ):
        octave = OctaveBand(octave_select)

        lti = limit_table.index.to_numpy(copy=True)
        lti[lti == 0] = 1.
        lti[lth] = 1 + (g ** (1 / (2 * octave_select)) - 1) / (g ** .5 - 1) * (g ** lti[lth] - 1)
        lti[ltl] = 1 / lti[lth][::-1]

        for bnd in octave.f.index:
            lti_band = lti * octave.f.loc[bnd, 'fm']
            print(octave.f.loc[bnd, 'fm'], lti_band[0], lti_band[-1])
            # sos digital type
            sos = octave.band_filter(bnd, analog=False, output='sos', fs=fs_select)
            w, h = spsig.freqz_sos(sos, fs=fs_select, worN=np.linspace(lti_band[0], lti_band[-1], 1001))

            plt.figure(f'1/{octave_select} octave band (amplitude)', figsize=(16, 4))
            plt.plot(lti_band, limit_table['limit 1-'], 'k:')
            plt.plot(lti_band, limit_table['limit 1+'], 'k--')
            plt.vlines(octave.f.loc[bnd, ['f1', 'f2']], -5, 90, colors='0.75', linestyles=':')

            plt.semilogx(w[0 < w], -20 * np.log10(np.abs(h[0 < w])), label='sos digital', color='tab:red')

            plt.figure(f'1/{octave_select} octave band (phase)', figsize=(16, 4))
            plt.semilogx(w[0 < w], 2 * np.pi / w[0 < w] * np.angle(h[0 < w]), label='sos digital',
                         # color='tab:red'
                         )
            plt.vlines(octave.f.loc[bnd, ['f1', 'f2']], -5, 90, colors='0.75', linestyles=':')

        plt.figure(f'1/{octave_select} octave band (amplitude)', figsize=(16, 4))
        plt.vlines([fs_select / 2], -5, 90, colors='k', )
        plt.xlim(octave.f.loc[octave.band_range[0], 'f1'] / 1.1, 1.1 * fs_select / 2)
        plt.ylim(20, -1)
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Octave band filter attenuation (dB)')
        plt.subplots_adjust(.05, .125, .99, .99)
        plt.grid()

        plt.figure(f'1/{octave_select} octave band (phase)', figsize=(16, 4))
        plt.vlines([fs_select / 2], -5, 90, colors='k', )
        plt.xlim(octave.f.loc[octave.band_range[0], 'f1'] / 1.1, 1.1 * fs_select / 2)
        plt.ylim(-1.1, 1.1)
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Octave band filter phase shift (seconds)')
        plt.subplots_adjust(.05, .125, .99, .99)
        plt.grid()

    plt.show()

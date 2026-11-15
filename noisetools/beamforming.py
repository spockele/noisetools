"""Beamforming functions based on the descriptions by Merino-Martinez [1]_.

References
----------
.. [1] R. Merino-Martínez, ‘Microphone arrays for imaging of aerospace noise sources’, Doctoral thesis,
    Delft University of Technology, Delft, Netherlands, 2018. doi: 10.4233/uuid:a3231ea9-1380-44f4-9a93-dbbd9a26f1d6.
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

import scipy.signal as spsig
from typing import Literal
import pandas as pd
import numpy as np


__all__ = ['cfdbf_1d', 'functional_1d', 'clean_1d']


def _cross_spectral_matrix(dat: np.ndarray,
                           stft: spsig.ShortTimeFFT,
                           f_range: tuple[float, float] | None = None,
                           cal: np.ndarray | None = None,
                           f_cal: np.ndarray | None = None,
                           ):
    """Compute the cross-spectral matrix for given array data.

    Parameters
    ----------
    dat: numpy.ndarray
        Microphone signal data in a 2-dimensional numpy array. Microphones on axis 0, and time on axis 1.
    stft: scipy.signal.ShortTimeFFT
        Instance of the ShortTimeFFT class that matches the sampling frequency of the entered data. This instance will
        be used to calculate the STFT of the signals in dat.
    f_range: tuple[float, float], optional (default = None)
        Tuple with minimum and maximum frequency (Hz) for which to calculate the CSM and return a masking array.
    cal: numpy.ndarray, optional (default = None)
        Calibration data in a 2-dimensional array. Microphones on axis 0, and frequency on axis 1.
        Frequencies do not have to match the instance of ShortTimeFFT.
        Size of axis 0 must match axis 0 of ```dat```.
    f_cal: numpy.ndarray, optional (default = None)
        1D array of frequencies of the calibration data. Should match axis 1 of ```cal```.

    Returns
    -------
    fltr: 1D numpy.ndarray containing a mask to filter future results to match f_range.
    csm: 3D numpy.ndarray containing the CSMs of the entered data, at all frequencies of the ShortTimeFFT instance.
        Axis 0 matches the filtered frequencies of stft.
        Axis 1 and 2 have a shape matching the CSM for the number of microphones in the data array.
        To select the CSM of a given frequency at index fi, use csm[fi].

    """
    if cal is not None:
        if cal.shape[0] != dat.shape[0]:
            raise ValueError(f'Calibration array does not contain the same number of microphones as the data array. '
                             f'Expected {dat.shape[0]}, got {cal.shape[0]}.'
                             )
        if f_cal is None:
            raise SyntaxError('Parameter `f_cal` should be defined when calibration data is given.')
        elif f_cal.size != cal.shape[1]:
            raise ValueError(f'Calibration frequency array size does not match the given calibration array shape. '
                             f'Expected {cal.shape[0]}, got {f_cal.size}.'
                             )


    # Create the filter array to limit the frequency range.
    if f_range is None:
        fltr = np.ones(stft.f.size, dtype=bool)
    else:
        fltr = (f_range[0] <= stft.f) & (stft.f <= f_range[1])

    # Prepare the array to store the STFT.
    x_fft = np.zeros((stft.f[fltr].size, dat.shape[0], stft.t(dat.shape[1]).size, ), dtype=complex)

    # Loop over all microphones
    for mi in range(dat.shape[0]):
        # Determine the STFT of the signal.
        x_fft[:, mi, :] = stft.stft(dat[mi, :])[fltr, :]

        # Apply the calibration values (linearly interpolated to match STFT frequencies).
        if cal is not None:
            x_fft[:, mi, :] *= np.interp(stft.f[fltr], f_cal, cal[mi, :]).reshape((-1, 1))

    # Determine the time-averaged CSM <XX*>
    # x_fft has 3 axes: (frequency (f), microphone (m), time (t)).
    # This is expanded with an extra axis to: (f, m, 1, t) and (f, 1, m, t)
    # The multiplication results in axes: (f, m, m, t), where the (m, m) axes contain the CSMs. Thus (f, CSM(f,t), t).
    # This is time averaged to obtain the time averaged CSM for all frequencies. Thus (f, m, m) -> (f, CSM(f))
    csm = np.mean(x_fft[:, :, np.newaxis, :] * x_fft[:, np.newaxis, :, :].conj(), axis=3)

    return fltr, csm


def _steering_vector_1d(f: float,
                        scan_xy: tuple[float, float],
                        scan_z: float,
                        mic_xy: tuple[float, float],
                        mic_z: np.ndarray,
                        norm: bool = False,
                        ):
    """Calculate the steering vector for 1D beamforming of a singular scan point.

    Parameters
    ----------
    f: float
        Single frequency to determine the steering vector for.
    scan_xy: tuple[float, float]
        x and y coordinates (in metres) of the scan line.
    scan_z: float
        z coordinate (in metres) of the scan point on the scan line
    mic_xy: tuple[float, float]
        x and y coordinates (in metres) of the microphone array line.
    mic_z: numpy.ndarray
        z coordinates (in metres) of the individual microphones on the array line.
    norm: bool, optional (default = False)
        Boolean to toggle normalisation of the steering vector

    Returns
    -------
    1D Numpy.ndarray containing the requested array steering vector.

    """
    # Calculate the distance(s) between the scan point and the microphone(s).
    r = np.sqrt((mic_xy[0] - scan_xy[0]) ** 2 + (mic_xy[1] - scan_xy[1]) ** 2 + (mic_z - scan_z) ** 2)
    # Determine the distance-corrected steering vector.
    g = (np.exp(-2j * np.pi * f * r / 343.) / r).reshape((-1, 1))

    # Return normalised vector if this is selected.
    if norm:
        return g / (g.T.conj() @ g).item()
    else:
        return g


def cfdbf_1d(dat: np.ndarray,
             stft: spsig.ShortTimeFFT,
             scan_xy: tuple[float, float],
             scan_z: np.ndarray,
             mic_xy: tuple[float, float],
             mic_z: np.ndarray,
             f_range: tuple[float, float] | None = None,
             cal: np.ndarray | None = None,
             f_cal: np.ndarray | None = None,
             dz_spi: float | None = None,
             nz_spi: int = 11,
             verbose: bool = False,
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1D conventional frequency-domain beamforming function with optional Source-Power Integration (SPI).

    Parameters
    ----------
    dat: numpy.ndarray
        Microphone signal data in a 2-dimensional array. Microphones on axis 0, and time on axis 1.
    stft: scipy.signal.ShortTimeFFT
        Instance of the ShortTimeFFT class that matches the sampling frequency of the entered data. This instance will
        be used to calculate the STFT of the signals for use in the CSM.
    scan_xy: tuple[float, float]
        Tuple with the x- and y-coordinate (in metres) of the scan line.
    scan_z: numpy.ndarray
        1D array with the z-coordinates (in metres) of the scan points on the scan line
    mic_xy: tuple[float, float]
        Tuple with the x- and y-coordinate (in metres) of the microphone array line.
    mic_z: numpy.ndarray
        1D array with the z-coordinates (in metres) of the microphones on the array line.
    f_range: tuple[float, float], optional (default = None)
        Tuple with minimum and maximum frequency (Hz) for which to beamform.
    cal: numpy.ndarray, optional (default = None)
        Calibration data in a 2-dimensional array. Microphones on axis 0, and frequency on axis 1.
        Frequencies do not have to match the instance of ShortTimeFFT.
        Size of axis 0 must match axis 0 of ```dat```.
    f_cal: numpy.ndarray, optional (default = None)
        1D array of frequencies of the calibration data. Should match axis 1 of ```cal```.
    dz_spi: float, optional
        Half width (in metres) of the source-power integration (SPI) region.
    nz_spi: int, optional
        Number of calculation points for the source-power integration (SPI).
    verbose: bool, optional (default = False)
        Show progress of the beamforming function in the terminal.

    Returns
    -------
    3 numpy arrays:
        - 1D array with the beamformed frequencies (Hz).
        - 1D array with z-coordinates of the scan points (m).
        - 2D array with beamforming output for each scan point and frequency (dB). Frequency on axis 0 and scan points on axis 1.

    """
    # Get the frequency filter and cross-spectral matrix (CSM).
    fltr, csm = _cross_spectral_matrix(dat, stft, f_range, cal, f_cal)
    # Initialise the beamforming output array.
    beamform = np.zeros((stft.f[fltr].size, scan_z.shape[0]), dtype=complex)

    # Loop over the filtered frequencies.
    for fi, f in enumerate(stft.f[fltr]):
        if not fi % 50 and fi and verbose:
            print(f'Beamforming (CFDBF) @ {str(round(f, 1)).rjust(8, ' ')} Hz')

        # Loop over the scan points.
        for si, sz in enumerate(scan_z):
            # Do SPI if this is set up.
            if dz_spi is not None:
                # Set up the SPI scan grid.
                scan_z_spi = np.linspace(sz - dz_spi, sz + dz_spi, nz_spi, dtype=float)

                # Initialise the SPI beamform output arrays.
                wcw = np.empty(nz_spi, dtype=complex)
                wgw = np.empty(nz_spi, dtype=complex)

                # Create the steering vector for the centre point of the SPI region.
                rk = np.sqrt((mic_xy[0] - scan_xy[0]) ** 2 + (mic_xy[1] - scan_xy[0]) ** 2 + (mic_z - sz) ** 2)
                gk = (np.exp(-2j * np.pi * f * rk / 343.) / rk).reshape((-1, 1))
                # Loop over the SPI region.
                for szi, szs in enumerate(scan_z_spi):
                    # Compute the normalised steering vector.
                    w = _steering_vector_1d(f, scan_xy, szs, mic_xy, mic_z, norm=True)
                    # Compute the beamforming output.
                    wcw[szi] = (w.T.conj() @ csm[fi] @ w).item()
                    wgw[szi] = (w.T.conj() @ (gk @ gk.T.conj()) @ w).item()

                # Integrate over the SPI region and normalise.
                beamform[fi, si] = np.sum(wcw) / np.sum(wgw)

            # CFDBF withtout SPI
            else:
                # Compute the normalised steering vector.
                w = _steering_vector_1d(f, scan_xy, sz, mic_xy, mic_z, norm=True)
                # Compute the beamforming output.
                beamform[fi, si] = (w.T.conj() @ csm[fi] @ w).item()

    return stft.f[fltr], scan_z, 10 * np.log10(np.abs(beamform) / 4e-10)


def functional_1d(dat: np.ndarray,
                  stft: spsig.ShortTimeFFT,
                  nu: float,
                  scan_xy: tuple[float, float],
                  scan_z: np.ndarray,
                  mic_xy: tuple[float, float],
                  mic_z: np.ndarray,
                  f_range: tuple[float, float] | None = None,
                  cal: np.ndarray | None = None,
                  f_cal: np.ndarray | None = None,
                  verbose: bool = False,
                  ):
    """1D functional frequency-domain beamforming function.

    Parameters
    ----------
    dat: numpy.ndarray
        Microphone signal data in a 2-dimensional array. Microphones on axis 0, and time on axis 1.
    stft: scipy.signal.ShortTimeFFT
        Instance of the ShortTimeFFT class that matches the sampling frequency of the entered data. This instance will
        be used to calculate the STFT of the signals for use in the CSM.
    nu: float
        Functional beamforming "gain" factor. nu = 1 results in conventional beamforming.
    scan_xy: tuple[float, float]
        Tuple with the x- and y-coordinate (in metres) of the scan line.
    scan_z: numpy.ndarray
        1D array with the z-coordinates (in metres) of the scan points on the scan line
    mic_xy: tuple[float, float]
        Tuple with the x- and y-coordinate (in metres) of the microphone array line.
    mic_z: numpy.ndarray
        1D array with the z-coordinates (in metres) of the microphones on the array line.
    f_range: tuple[float, float], optional (default = None)
        Tuple with minimum and maximum frequency (Hz) for which to beamform.
    cal: numpy.ndarray, optional (default = None)
        Calibration data in a 2-dimensional array. Microphones on axis 0, and frequency on axis 1.
        Frequencies do not have to match the instance of ShortTimeFFT.
        Size of axis 0 must match axis 0 of ```dat```.
    f_cal: numpy.ndarray, optional (default = None)
        1D array of frequencies of the calibration data. Should match axis 1 of ```cal```.
    verbose: bool, optional (default = False)
        Show progress of the beamforming function in the terminal.

    Returns
    -------
    3 numpy arrays:
        - 1D array with the beamformed frequencies (Hz).
        - 1D array with z-coordinates of the scan points (m).
        - 2D array with beamforming output for each scan point and frequency (dB). Frequency on axis 0 and scan points on axis 1.

    """
    # Get the frequency filter and cross-spectral matrix (CSM).
    fltr, csm = _cross_spectral_matrix(dat, stft, f_range, cal, f_cal)
    # Initialise the beamforming output array.
    beamform = np.zeros((stft.f[fltr].size, scan_z.shape[0]), dtype=complex)

    # Loop over the filtered frequencies.
    for fi, f in enumerate(stft.f[fltr]):
        if not fi % 50 and fi and verbose:
            print(f'Beamforming (Functional nu = {nu}) @ {str(round(f, 1)).rjust(8, ' ')} Hz')

        # Eigenvalue decomposition of the CSM.
        sm, um = np.linalg.eig(csm[fi])
        # Compute functional CSM.
        mat = um @ np.diag(sm ** (1 / nu)) @ um.T.conj()
        # Loop over the scan points.
        for si, sz in enumerate(scan_z):
            # Compute the steering vector.
            g = _steering_vector_1d(f, scan_xy, sz, mic_xy, mic_z)
            # Compute the steering vector norm.
            gn2 = (g.T.conj() @ g).item()
            # Compute the functional beamforming result
            beamform[fi, si] = (((g.T.conj() @ mat @ g).item() / gn2) ** nu) / gn2

    return stft.f[fltr], scan_z, 10 * np.log10(np.abs(beamform) / 4e-10)


def clean_1d(dat: np.ndarray | pd.DataFrame,
             stft: spsig.ShortTimeFFT,
             mode: Literal['psf', 'sc'],
             scan_xy: tuple[float, float],
             scan_z: np.ndarray,
             mic_xy: tuple[float, float],
             mic_z: np.ndarray,
             f_range: tuple[float, float] | None = None,
             cal: np.ndarray | pd.DataFrame | None = None,
             f_cal: np.ndarray | None = None,
             loop_gain: float | None = None,
             csm_tol: float | np.floating = 1e-4,
             max_iter: int | np.integer = 100,
             clean_beam: float | None = None,
             verbose: bool = False,
             ):
    """1D beamforming using either Clean-PSF or Clean-SC algorithms

    Parameters
    ----------
    dat: numpy.ndarray
        Microphone signal data in a 2-dimensional array. Microphones on axis 0, and time on axis 1.
    stft: scipy.signal.ShortTimeFFT
        Instance of the ShortTimeFFT class that matches the sampling frequency of the entered data. This instance will
        be used to calculate the STFT of the signals for use in the CSM.
    mode: Literal['psf', 'sc']
        Select either Clean-PSF or Clean-SC method.
    scan_xy: tuple[float, float]
        Tuple with the x- and y-coordinate (in metres) of the scan line.
    scan_z: numpy.ndarray
        1D array with the z-coordinates (in metres) of the scan points on the scan line
    mic_xy: tuple[float, float]
        Tuple with the x- and y-coordinate (in metres) of the microphone array line.
    mic_z: numpy.ndarray
        1D array with the z-coordinates (in metres) of the microphones on the array line.
    f_range: tuple[float, float], optional (default = None)
        Tuple with minimum and maximum frequency (Hz) for which to beamform.
    cal: numpy.ndarray, optional (default = None)
        Calibration data in a 2-dimensional array. Microphones on axis 0, and frequency on axis 1.
        Frequencies do not have to match the instance of ShortTimeFFT.
        Size of axis 0 must match axis 0 of ```dat```.
    f_cal: numpy.ndarray, optional (default = None)
        1D array of frequencies of the calibration data. Should match axis 1 of ```cal```.
    loop_gain: float, optional
        Gain for the clean algorithm loops. Defaults to 1.00 for PSF and 0.99 for SC.
    csm_tol: float, optional (default = 1e-4)
        Stopping criterion for the convergence of the degraded CSM.
    max_iter: int, optional (default = 100)
        Stopping criterion for the maximum number of CSM iterations.
    clean_beam: float, optional
        Gaussian size of the source(s) (in metres) that will be put in the source map.
    verbose: bool, optional (default = False)
        Show progress of the beamforming function in the terminal.

    Returns
    -------
    3 numpy arrays:
        - 1D array with the beamformed frequencies (Hz).
        - 1D array with z-coordinates of the scan points (m).
        - 2D array with source map each scan point and frequency (dB). Frequency on axis 0 and scan points on axis 1.

    """
    # Get the frequency filter and cross-spectral matrix (CSM).
    fltr, csm = _cross_spectral_matrix(dat, stft, f_range, cal, f_cal)
    # Initialise the source map array.
    source_map = np.zeros((stft.f[fltr].size, scan_z.shape[0]), dtype=complex)
    # Set up the loop gain.
    if loop_gain is None:
        loop_gain = 1. if mode == 'psf' else .99
    # Create a masking array to remove the CSM diagonal.
    diag_mask = 1 - np.diag(np.ones(csm.shape[1]))

    # Initialise tracker to estimate average number of iterations per frequency between terminal prints.
    ci = 0
    # Loop over the filtered frequencies.
    for fi, f in enumerate(stft.f[fltr]):
        ci -= 1
        # Initialise beamform output array for this frequency.
        beamform = np.zeros((scan_z.shape[0]), dtype=complex)

        # Compute the norm of the CSM for this frequency, without the diagonal.
        csm_norm = np.linalg.norm(csm[fi] * diag_mask)
        # Copy the CSM to use for computation of the degraded CSM.
        csm_deg = csm[fi].copy()

        # Set the stopping boolean.
        crit = True
        # Initialise the number of iterations that guarantees a start.
        ii = -1
        # Loop until one stopping criterion is met.
        while crit and ii < int(max_iter / loop_gain):
            # Loop over the scan grid.
            for si, sz in enumerate(scan_z):
                # Compute the steering vector.
                w = _steering_vector_1d(f, scan_xy, sz, mic_xy, mic_z, norm=True)
                # Compute the beamforming output with the degraded CSM.
                beamform[si] = (w.T.conj() @ csm_deg @ w).item()

            # Find the maximum in the degraded beamforming output.
            idx_max = np.argmax(beamform)

            # Add the maximum beamforming value to the source map.
            if clean_beam is None:
                source_map[fi, idx_max] += loop_gain * beamform[idx_max]
            else:
                # Expand the source to a Gaussian point if a width is given.
                source_map[fi, :] += loop_gain * beamform[idx_max] * 2 ** (-((scan_z - scan_z[idx_max]) / clean_beam) ** 2)

            # Compute the Source component of the identified source.
            if mode == 'sc':
                w_max = _steering_vector_1d(f, scan_xy, scan_z[idx_max], mic_xy, mic_z, norm=True)
                h_max = csm_deg @ w_max / beamform[idx_max]

            elif mode == 'psf':
                h_max = _steering_vector_1d(f, scan_xy, scan_z[idx_max], mic_xy, mic_z, norm=False)

            # Compute the norm of the current degraded CSM.
            csm_deg_norm = np.linalg.norm(csm_deg * diag_mask)
            # Further degrade the CSM.
            csm_deg = csm_deg - loop_gain * beamform[idx_max] * (h_max @ h_max.T.conj())
            # Compute amount of degradation of the CSM to compare with the stopping criterion.
            crit = (abs(np.linalg.norm(csm_deg * diag_mask) - csm_deg_norm) / csm_norm) > csm_tol * loop_gain

            # Increase iteration counters.
            ii += 1
            ci += 1

        # Printing stuff for verbose mode.
        n_skip = round(50 * loop_gain)
        if not fi % n_skip and fi and verbose:
            print(f'Beamforming (CLEAN-{mode.upper()}) @ {str(round(f, 1)).rjust(8, ' ')} Hz (~{str(round(ci / n_skip, 1)).rjust(6, ' ')} iter. / freq.)')
            ci = 0

        # Conventional beamforming of the degraded CSM to add to the source map.
        for si, sz in enumerate(scan_z):
            w = _steering_vector_1d(f, scan_xy, sz, mic_xy, mic_z, norm=True)
            source_map[fi, si] += (w.T.conj() @ csm_deg @ w).item()

    return stft.f[fltr], scan_z, 10 * np.log10(np.abs(source_map) / 4e-10)

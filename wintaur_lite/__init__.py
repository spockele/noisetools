"""WinTAur Lite: a lightweight version of the original WinTAur [1]_ for improved computational times.
Compared to WinTAur [2]_, this code uses the built-in propagation in HAWC2 combined with the Embleton, Piercy and Daigle
model for ground reflections [3]_, and the atmospheric absorption mode by Bass et al. [4]_.

This base module contains the code that unifies the individual models and functions.

References
----------
.. [1] J. S. Pockelé, WinTAur - Wind Turbine Auralisation tool. (Nov. 13, 2023). Zenodo. doi: 10.5281/ZENODO.10118451.
.. [2] J. S. Pockelé, ‘Auralisation of Modelled Wind Turbine Noise for Psychoacoustic Listening Experiments’,
    Master Thesis, Delft University of Technology and Technical University of Denmark, Delft, Netherlands, 2023.
.. [3] T. F. W. Embleton, J. E. Piercy, and G. A. Daigle, ‘Effective flow resistivity of ground surfaces determined by
    acoustical measurements’, The Journal of the Acoustical Society of America, vol. 74, no. 4, pp. 1239–1244,
    Oct. 1983, doi: 10.1121/1.390029.
.. [4] H. E. Bass, L. C. Sutherland, A. J. Zuckerwar, D. T. Blackstock, and D. M. Hester, ‘Atmospheric absorption of
    sound: Further developments’, The Journal of the Acoustical Society of America, vol. 97, no. 1, pp. 680–683,
    Jan. 1995, doi: 10.1121/1.412989.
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

from configobj import ConfigObj, flatten_errors, get_extra_values
from configobj.validate import Validator, VdtMissingValue
from noisetools import hawc2 as h2
import scipy.io as spio
import pandas as pd
import numpy as np
import warnings
import os

import matplotlib.pyplot as plt

from constants import *
import hawc2_connect as h2c
import ground_reflection as gr
import atmospheric_absorption as aa
import sound_reconstruction as sr

# Define the WinTAurCase configspec.
configspec_path = os.path.abspath(os.path.join('wintaur_lite', 'configspec.aurlite'))
configspec = ConfigObj(configspec_path, interpolation=False, list_values=False, _inspec=True)
# Create a configobj.validate.Validator instance.
validator = Validator()


class WinTAurCase(ConfigObj):
    """
    Subclass of ConfigObj to manage a WinTAur Lite case.

    Parameters
    ----------
    project_path: str | os.PathLike
        Path to the WinTAur Lite project folder.
    case_name: str | os.PathLike
        Name of the case file as a path relative to the project folder. Without the .aurlite file extension.

    """
    def __init__(self, project_path: str | os.PathLike, case_name: str | os.PathLike):
        self.project_path = project_path
        self.case_name = case_name
        # Define the path of this specific case.
        self.case_path: str = os.path.join(project_path, case_name + '.aurlite')
        # Initialise the ConfigObj class.
        super().__init__(self.case_path, configspec=configspec)

        # Run the validation of the case file.
        validation = self.validate(validator, preserve_errors=True)

        # Check for HAWC2 output files.
        if (not os.path.exists(h2c.fname_hawc2_noise_psd(self.project_path, self.case_name, 1))
                and not self['hawc2_noise']['run']):

            raise FileNotFoundError("Section hawc2_noise, entry 'run': No HAWC2 noise output found for this case. "
                                    "Set hawc2_noise.run to True.")

        # Go over the errors in the validation.
        for section, key, error in flatten_errors(self, validation):
            # If there is an actual Exception, change the message and raise it.
            if issubclass(type(error), Exception):
                msg = error.args[0]
                msg = f"Section {section}, entry '{key}': " + msg
                error.args = (msg, )
                raise error

            # If the error is a boolean, and it is False, a section entry is missing. Raise a VdtMissingValue.
            elif isinstance(error, bool) and not (section[0] == 'hawc2_noise' and not self['hawc2_noise']['run']):
                if not error:
                    raise VdtMissingValue(f"Section {section}, entry '{key}': no value provided.")

        # Initialise collection of warnings for extra values.
        extra_warn = []
        # Get the extra entries outside the configspec.
        extra_values = get_extra_values(self, )
        # Loop over these extra entries.
        for section, key in extra_values:
            extra_warn.append(f"Section {list(section)}, entry '{key}': this entry is not used by WinTAur.")

        # First raise a VdtMissingValue in case no observers are defined.
        if not self['observers'] and self['hawc2_noise']['run']:
            raise VdtMissingValue(f"Section ['observers']: no observers defined.")

        # Only after that, warn the user of extra entries in the case file.
        for warn_msg in extra_warn:
            warnings.warn(warn_msg, category=UserWarning, stacklevel=2)

    def _hawc2_noise(self):
        """
        Run the HAWC2 noise simulation for this case.

        Returns
        -------
        File paths for the:
            - Newly generated HTC file for this simulation case
            - Log file for this simulation case
            - Directory and file name for the HAWC2 base output files. (without the file extensions)

        """
        simulation_params = [
            {'name': 'time_stop', 'values': [self['hawc2_noise']['time'][1], ], 'comments': ''},
        ]
        wind_params = [
            {'name': 'density', 'values': [self['conditions']['dens'], ], 'comments': ''},
            {'name': 'wsp', 'values': [self['conditions']['ws'], ], 'comments': ''},
            {'name': 'tint', 'values': [self['conditions']['ti'] / 100., ], 'comments': ''},
            {'name': 'windfield_rotations', 'values': self['conditions']['wdir'], 'comments': ''},
            {'name': 'shear_format', 'values': [int(self['conditions']['shear'][0]), self['conditions']['shear'][1], ],
             'comments': ''},
        ]

        aero_noise_params = [
            {'name': 'noise_start_end_time', 'values': self['hawc2_noise']['time'], 'comments': ''},
            {'name': 'noise_deltat', 'values': [self['hawc2_noise']['dt'], ], 'comments': ''},
            {'name': 'inflow_turbulence_intensity', 'values': [self['conditions']['ti'], ], 'comments': ''},
            {'name': 'bldata_filename', 'values': [self['hawc2_noise']['bldata'], ], 'comments': ''},
            {'name': 'surface_roughness', 'values': [self['hawc2_noise']['z0'], ], 'comments': ''},
            {'name': 'turbulent_inflow_noise', 'values': [2, ], 'comments': ''},
            {'name': 'turbulent_inflow_thickness_correction', 'values': [1, ], 'comments': ''},
            {'name': 'trailing_edge_noise', 'values': [5, ], 'comments': ''},
            {'name': 'stall_noise', 'values': [1, ], 'comments': ''},
            {'name': 'tip_noise', 'values': [0, ], 'comments': ''},
        ]
        output_params = [
            {'type': 'general', 'name': 'time', 'args': [], 'comments': ''},
            {'type': 'wind', 'name': 'free_wind', 'args': [1, 0, 0, -self['hawc2_noise']['hub_height'], ],
             'comments': ''},
            {'type': 'aero', 'name': 'omega', 'args': [], 'comments': ''},
            {'type': 'aero', 'name': 'torque', 'args': [], 'comments': ''},
            {'type': 'aero', 'name': 'power', 'args': [], 'comments': ''},
            {'type': 'aero', 'name': 'thrust', 'args': [], 'comments': ''},
            {'type': 'aero', 'name': 'lambda', 'args': [], 'comments': ''},
        ]

        xyz_observers = []
        for observer in self['observers'].values():
            xyz_observers.append(observer['pos'])

        htc_outpath, log_file, res_file = h2c.simulate_hawc2_noise(self.project_path,
                                                                   self['hawc2_noise']['base_htc'],
                                                                   self.case_name,
                                                                   simulation_params,
                                                                   wind_params,
                                                                   output_params,
                                                                   aero_noise_params,
                                                                   xyz_observers)

        # Output the file paths of all files relevant to this case
        return htc_outpath, log_file, res_file

    def run(self) -> None:
        """

        Returns
        -------

        """
        if self['hawc2_noise']['run']:
            self._hawc2_noise()

        skip = 1
        # Loop over the existing microphone outputs of the HAWC2 noise output
        obs = 1
        while os.path.exists(h2c.fname_hawc2_noise_psd(self.project_path, self.case_name, obs)):
            # Load the noise file.
            h2_noise, h2_info, obs_pos = h2.read_hawc2_noise_psd(self.project_path, self.case_name, obs)

            # Get the PSD per blade
            blade1_psd = h2.extract_hawc2_noise(h2_noise, 'Blade 1', 'All')
            blade2_psd = h2.extract_hawc2_noise(h2_noise, 'Blade 2', 'All')
            blade3_psd = h2.extract_hawc2_noise(h2_noise, 'Blade 3', 'All')

            # Convert the blade azimuths to radians
            h2_info.loc[:, ['azim 0 (deg)', 'azim 1 (deg)', 'azim 2 (deg)']] = np.radians(
                h2_info.loc[:, ['azim 0 (deg)', 'azim 1 (deg)', 'azim 2 (deg)']] + 90.)

            # Set the source points at 85% of the blade radius.
            h2_info.loc[:, 'x1'] = h2_info.loc[:, 'hub x (m)'] + .85 * h2_info.loc[:, 'r (m)'] * np.cos(h2_info.loc[:, 'azim 0 (deg)'])
            h2_info.loc[:, 'y1'] = h2_info.loc[:, 'hub y (m)']
            h2_info.loc[:, 'z1'] = h2_info.loc[:, 'hub z (m)'] - .85 * h2_info.loc[:, 'r (m)'] * np.sin(h2_info.loc[:, 'azim 0 (deg)'])

            h2_info.loc[:, 'x2'] = h2_info.loc[:, 'hub x (m)'] + .85 * h2_info.loc[:, 'r (m)'] * np.cos(h2_info.loc[:, 'azim 1 (deg)'])
            h2_info.loc[:, 'y2'] = h2_info.loc[:, 'hub y (m)']
            h2_info.loc[:, 'z2'] = h2_info.loc[:, 'hub z (m)'] - .85 * h2_info.loc[:, 'r (m)'] * np.sin(h2_info.loc[:, 'azim 1 (deg)'])

            h2_info.loc[:, 'x3'] = h2_info.loc[:, 'hub x (m)'] + .85 * h2_info.loc[:, 'r (m)'] * np.cos(h2_info.loc[:, 'azim 2 (deg)'])
            h2_info.loc[:, 'y3'] = h2_info.loc[:, 'hub y (m)']
            h2_info.loc[:, 'z3'] = h2_info.loc[:, 'hub z (m)'] - .85 * h2_info.loc[:, 'r (m)'] * np.sin(h2_info.loc[:, 'azim 2 (deg)'])

            # Select from the time series using the skip parameter.
            t_select = h2_info.index[::skip]

            # Copy the PSDs for the direct and reflected signals per blade.
            blade1_psd_direct = np.sqrt(blade1_psd.copy()).loc[:, t_select]
            blade1_psd_reflect = np.sqrt(blade1_psd.copy()).loc[:, t_select]
            blade2_psd_direct = np.sqrt(blade2_psd.copy()).loc[:, t_select]
            blade2_psd_reflect = np.sqrt(blade2_psd.copy()).loc[:, t_select]
            blade3_psd_direct = np.sqrt(blade3_psd.copy()).loc[:, t_select]
            blade3_psd_reflect = np.sqrt(blade3_psd.copy()).loc[:, t_select]

            # Loop over time.
            for t in h2_info.index[::skip]:
                # Calculate the ground reflection for this timestep for blade 1
                direct_term, reflect_term, direct_dist, reflect_dist = gr.ground_reflection(
                    blade1_psd.index.to_numpy(), sigma_e_dict[self['conditions']['grnd']],
                    h2_info.loc[t, ['x1', 'y1', 'z1']].to_numpy(), np.array(obs_pos))
                # Calculate the direct and reflected atmospheric absorption for blade 1
                direct_abs = aa.atm_absorption(blade1_psd.index.to_numpy(), self['conditions']['humi'],
                                               self['conditions']['pres'], self['conditions']['temp'], direct_dist)
                reflect_abs = aa.atm_absorption(blade1_psd.index.to_numpy(), self['conditions']['humi'],
                                                self['conditions']['pres'], self['conditions']['temp'], reflect_dist)

                # Apply these correction spectra to the correct PSD.
                blade1_psd_direct.loc[:, t] *= np.abs(direct_abs * direct_term).flatten()
                blade1_psd_reflect.loc[:, t] *= np.abs(reflect_abs * reflect_term).flatten()

                # Calculate the ground reflection for this timestep for blade 2
                direct_term, reflect_term, direct_dist, reflect_dist = gr.ground_reflection(
                    blade2_psd.index.to_numpy(), sigma_e_dict[self['conditions']['grnd']],
                    h2_info.loc[t, ['x2', 'y2', 'z2']].to_numpy(), np.array(obs_pos))
                # Calculate the direct and reflected atmospheric absorption for blade 2
                direct_abs = aa.atm_absorption(blade2_psd.index.to_numpy(), self['conditions']['humi'],
                                               self['conditions']['pres'], self['conditions']['temp'], direct_dist)
                reflect_abs = aa.atm_absorption(blade2_psd.index.to_numpy(), self['conditions']['humi'],
                                                self['conditions']['pres'], self['conditions']['temp'], reflect_dist)

                # Apply these correction spectra to the correct PSD.
                blade2_psd_direct.loc[:, t] *= np.abs(direct_abs * direct_term).flatten()
                blade2_psd_reflect.loc[:, t] *= np.abs(reflect_abs * reflect_term).flatten()

                # Calculate the ground reflection for this timestep for blade 3
                direct_term, reflect_term, direct_dist, reflect_dist = gr.ground_reflection(
                    blade3_psd.index.to_numpy(), sigma_e_dict[self['conditions']['grnd']],
                    h2_info.loc[t, ['x3', 'y3', 'z3']].to_numpy(), np.array(obs_pos))
                # Calculate the direct and reflected atmospheric absorption for blade 3
                direct_abs = aa.atm_absorption(blade3_psd.index.to_numpy(), self['conditions']['humi'],
                                               self['conditions']['pres'], self['conditions']['temp'], direct_dist)
                reflect_abs = aa.atm_absorption(blade3_psd.index.to_numpy(), self['conditions']['humi'],
                                                self['conditions']['pres'], self['conditions']['temp'], reflect_dist)

                # Apply these correction spectra to the correct PSD.
                blade3_psd_direct.loc[:, t] *= np.abs(direct_abs * direct_term).flatten()
                blade3_psd_reflect.loc[:, t] *= np.abs(reflect_abs * reflect_term).flatten()

            # Reconstruct all required signals.
            blade1_sig_direct = sr.broadband_synthesis(blade1_psd_direct, overlap=3)
            blade1_sig_reflect = sr.broadband_synthesis(blade1_psd_reflect, overlap=3)
            blade2_sig_direct = sr.broadband_synthesis(blade2_psd_direct, overlap=3)
            blade2_sig_reflect = sr.broadband_synthesis(blade2_psd_reflect, overlap=3)
            blade3_sig_direct = sr.broadband_synthesis(blade3_psd_direct, overlap=3)
            blade3_sig_reflect = sr.broadband_synthesis(blade3_psd_reflect, overlap=3)

            # Sum these signals to create the final one.
            sig_final = (
                blade1_sig_direct + blade1_sig_reflect) + (
                blade2_sig_direct + blade2_sig_reflect) + (
                blade3_sig_direct + blade3_sig_reflect
            )

            # For now, plot the signals, to show the final results.
            plt.plot(blade1_sig_direct, '-', color='tab:blue')
            plt.plot(blade1_sig_reflect, ':', color='tab:blue')
            plt.plot(blade2_sig_direct, '-', color='tab:orange')
            plt.plot(blade2_sig_reflect, ':', color='tab:orange')
            plt.plot(blade3_sig_direct, '-', color='tab:green')
            plt.plot(blade3_sig_reflect, ':', color='tab:green')

            plt.plot(sig_final, 'k', alpha=0.5)
            plt.show()

            # spio.wavfile.write(f'test_obs{obs}_dt004.wav', 44100, sig_final)

            # Go to the next microphone position.
            obs += 1


if __name__ == '__main__':
    wtl_file = WinTAurCase('nrel-5mw-rwt', 'aeronoise')
    # print(wtl_file)
    # wtl_file._hawc2_noise()
    wtl_file.run()

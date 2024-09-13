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
import warnings
import os

import hawc2_connect as h2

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
        # Go over the errors in the validation.
        for section, key, error in flatten_errors(self, validation):
            # If there is an actual Exception, change the message and raise it.
            if issubclass(type(error), Exception):
                msg = error.args[0]
                msg = f"Section {section}, entry '{key}': " + msg
                error.args = (msg, )
                raise error

            # If the error is a boolean, and it is False, a section entry is missing. Raise a VdtMissingValue.
            elif isinstance(error, bool):
                if not error:
                    raise VdtMissingValue(f"Section {section}, entry '{key}': no value provided.")

        # Initialise some indicators.
        obs_present = False
        extra_warn = []
        # Get the extra entries outside the configspec.
        extra_values = get_extra_values(self, )
        # Loop over these extra entries.
        for section, key in extra_values:
            # If even one observer is present (as a subsection), everything is good :)
            if 'observers' in section and len(section) > 1:
                obs_present = True
            # In case it is not an observer, create a warning message.
            else:
                extra_warn.append(f"Section {list(section)}, entry '{key}': this entry is not used by WinTAur.")

        # First raise a VdtMissingValue in case no observers are defined.
        if not obs_present:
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

        htc_outpath, log_file, res_file = h2.simulate_hawc2_noise(self.project_path,
                                                                  self['hawc2_noise']['base_htc'],
                                                                  self.case_name,
                                                                  simulation_params,
                                                                  wind_params,
                                                                  output_params,
                                                                  aero_noise_params,
                                                                  xyz_observers)

        # Output the file paths of all files relevant to this case
        return htc_outpath, log_file, res_file


if __name__ == '__main__':
    wtl_file = WinTAurCase('nrel-5mw-rwt', 'test')
    wtl_file._hawc2_noise()

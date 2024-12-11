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
from wetb import hawc2
import numpy as np
import warnings
import os

from .atmospheric_absorption import *
from .sound_reconstruction import *
from .ground_reflection import *
from .hawc2_connect import *
from .constants import *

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
        self.wav_path = os.path.join(self.project_path, 'wav')
        self.base_wav_path = os.path.join(self.wav_path, case_name)
        # Initialise the ConfigObj class.
        super().__init__(self.case_path, configspec=configspec)

        # Run the validation of the case file.
        validation = self.validate(validator, preserve_errors=True)

        # Check for HAWC2 output files.
        if (not os.path.exists(h2.fname_hawc2_noise_psd(self.project_path, self.case_name, 1))
                and not self['hawc2_noise']['run']):

            raise FileNotFoundError(f"{self.case_name}, Section hawc2_noise, entry 'run': "
                                    f"No HAWC2 noise output found for this case. Set hawc2_noise.run to True.")

        # Go over the errors in the validation.
        for section, key, error in flatten_errors(self, validation):
            # If there is an actual Exception, change the message and raise it.
            if issubclass(type(error), Exception):
                msg = error.args[0]
                msg = f"{self.case_name}, Section {section}, entry '{key}': " + msg
                error.args = (msg, )
                raise error

            # If the error is a boolean, and it is False, a section entry is missing. Raise a VdtMissingValue.
            # Extra check for the hawc2_noise section, as this may not be required if hawc2_noise.run == False.
            elif isinstance(error, bool) and not (section[0] == 'hawc2_noise' and not self['hawc2_noise']['run']):
                if not error:
                    raise VdtMissingValue(f"{self.case_name}, Section {section}, entry '{key}': no value provided.")

        # Initialise collection of warnings for extra values.
        extra_warn = []
        # Get the extra entries outside the configspec.
        extra_values = get_extra_values(self, )
        # Loop over these extra entries.
        for section, key in extra_values:
            extra_warn.append(f"Section {list(section)}, entry '{key}': this entry is not used by WinTAur.")

        # First raise a VdtMissingValue in case no observers are defined.
        if not self['observers'] and self['hawc2_noise']['run']:
            raise VdtMissingValue(f"{self.case_path}: Section ['observers']: no observers defined.")

        # Only after that, warn the user of extra entries in the case file.
        for warn_msg in extra_warn:
            warnings.warn(warn_msg, category=UserWarning, stacklevel=2)

    def __repr__(self) -> str:
        return f"<WinTAurCase: '{self.case_name}' in project '{self.project_path}'>"

    def _hawc2_noise(self) -> None:
        """
        Run the HAWC2 noise simulation for this case.
        """
        # Set the paths of the HAWC2 model and htc file.
        model_path: str = os.path.abspath(self.project_path)
        htc_path: str = os.path.join(model_path, self['hawc2_noise']['base_htc'])
        htc_outpath = os.path.join(model_path, 'htc', f'{self.case_name}.htc')
        # Load the base htc file.
        base_htc = hawc2.HTCFile(filename=htc_path, modelpath=model_path)
        # Create the new htc file
        htc = hawc2.HTCFile(filename=htc_outpath, modelpath=model_path)

        # Remove the sections of the htc file.
        del htc.simulation
        del htc.wind
        del htc.output

        # Add the simulation section.
        htc.add_section(section_name='simulation',
                        members={'time_stop': self['hawc2_noise']['time'][1],
                                 'solvertype': 1,
                                 'on_no_convergence': 'continue',
                                 'logfile': f'./log/{self.case_name}.log',
                                 }
                        )
        htc.simulation.add_section(section_name='newmark',
                                   members={'deltat': self['hawc2_noise']['simulation_dt']}
                                   )

        # Add the turbine structure definition.
        htc.add_section(section_name=base_htc.new_htc_structure.section_name,
                        section=base_htc.new_htc_structure.copy())

        # Determine the methods used in the wind section.
        turb_method = base_htc.wind.turb_format.values[0]
        tower_shadow_method = base_htc.wind.tower_shadow_method.values[0]
        # Redo the wind section with data relevant to current interval.
        htc.add_section(section_name='wind',
                        allow_duplicate=True,
                        members={'wsp': round(self['hawc2_noise']['ws'], 3),
                                 'density': round(self['conditions']['dens'], 3),
                                 'tint': round(self['hawc2_noise']['ti'] / 100., 5),
                                 'horizontal_input': 1,
                                 'center_pos0': [0., 0., -self['hawc2_noise']['hub_height']],
                                 'windfield_rotations': self['hawc2_noise']['wdir'],
                                 'shear_format': [int(self['hawc2_noise']['shear'][0]),
                                                  self['hawc2_noise']['shear'][1]
                                                  ],
                                 'turb_format': turb_method,
                                 'tower_shadow_method': tower_shadow_method,
                                 },
                        )

        # Add the tower shadow potential section again.
        # This is based on the tower_shadow_method variable in the base htc file.
        if int(tower_shadow_method) == 1:
            htc.wind.add_section(section_name='tower_shadow_potential',
                                 section=base_htc.wind.tower_shadow_potential.copy()
                                 )
        elif int(tower_shadow_method) == 2:
            htc.wind.add_section(section_name='tower_shadow_jet',
                                 section=base_htc.wind.tower_shadow_jet.copy()
                                 )
        elif int(tower_shadow_method) == 3:
            htc.wind.add_section(section_name='tower_shadow_potential_2',
                                 section=base_htc.wind.tower_shadow_potential_2.copy()
                                 )

        if int(turb_method) == 1:
            # Add the mann turbulence section again.
            htc.wind.add_section(section_name='mann',
                                 section=base_htc.wind.mann.copy()
                                 )
        elif int(turb_method) == 2:
            # Add the flex turbulence section again.
            htc.wind.add_section(section_name='flex',
                                 section=base_htc.wind.flex.copy()
                                 )

        # Add the aero section.
        htc.add_section(section_name='aero',
                        section=base_htc.aero.copy())
        # Add the base aeronoise section.
        htc.aero.add_section(section_name='aero_noise',
                             allow_duplicate=True,
                             members={'noise_start_end_time': self['hawc2_noise']['time'],
                                      'noise_deltat': self['hawc2_noise']['noise_dt'],
                                      'atmospheric_pressure': round(self['conditions']['pres'], 3),
                                      'temperature': round(self['conditions']['temp'], 3),
                                      'octave_bandwidth': 3,
                                      'bldata_filename': self['hawc2_noise']['bldata'],
                                      'turbulent_inflow_noise': 2,
                                      'turbulent_inflow_thickness_correction': 1,
                                      'inflow_turbulence_intensity': round(self['hawc2_noise']['ti'], 3),
                                      'surface_roughness': 1.00,
                                      'trailing_edge_noise': 5,
                                      'stall_noise': 1,
                                      'tip_noise': 0,
                                      'output_filename': self.case_name,
                                      }
                             )

        # Add the noise observation points to the htc file.
        [htc.aero.aero_noise.add_line('xyz_observer', observer['pos'], comments='')
         for observer in self['observers'].values()]

        # Add the dll section
        htc.add_section(section_name='dll', section=base_htc.dll.copy())

        # Create a new output section.
        htc.add_section(section_name='output', )
        # Change the name of the output files.
        htc.output.filename = f'./res/{self.case_name}'
        htc.output.add_sensor('general', 'time')
        htc.output.add_sensor('aero', 'omega', [])
        htc.output.add_sensor('aero', 'torque', [])
        htc.output.add_sensor('aero', 'power', [])
        htc.output.add_sensor('aero', 'thrust', [])
        htc.output.add_sensor('aero', 'lambda', [])

        # Save the htc file
        htc.save(htc_outpath)
        # Run HAWC2 simulation
        simulate_hawc2_noise(model_path, htc.filename, self.case_name, )

    def run(self) -> None:
        """
        Run this auralisation case.
        """
        # Run HAWC2 if so desired by the input file.
        if self['hawc2_noise']['run']:
            print(f'\tRunning HAWC2 simulation.')
            self._hawc2_noise()

        # Create the wav file output folder in the project directory.
        if not os.path.exists(self.wav_path):
            os.mkdir(self.wav_path)

        # Loop over the existing microphone outputs of the HAWC2 noise output
        obs = 1
        while os.path.exists(h2.fname_hawc2_noise_psd(self.project_path, self.case_name, obs)):
            print(f'\tAuralising noise for observer position {obs}.')
            # Load the noise file.
            h2_noise, h2_info, obs_pos = h2.read_hawc2_noise_psd(self.project_path, self.case_name, obs)

            # Define the expected hop size.
            nhop = int(self['reconstruction']['fs'] * (h2_info.index[1] - h2_info.index[0])) + 1
            # Calculate the expected signal length.
            #   The second term compensates for uneven overlap values resulting in slightly shorter signals.
            expected_signal_length = nhop * h2_info.index.size - (self['reconstruction']['overlap'] % 2) * nhop // 2
            # Initialise lists to store the per-blade direct and reflected signals to.
            sig_direct = np.empty((3, expected_signal_length))
            sig_reflect = np.empty((3, expected_signal_length))

            # Loop over the three blades
            for blade in (1, 2, 3):
                # Extract the specific PSD for this blade
                psd = h2.extract_hawc2_noise(h2_noise, f'Blade {blade}', 'All')
                # Extract the azimuth angle time series for this blade.
                azim = np.radians(h2_info.loc[:, f'azim {blade} (deg)'])

                # Set the source point at 85% of the blade radius.
                x = h2_info.loc[:, 'hub x (m)'] - .85 * h2_info.loc[:, 'r (m)'] * np.sin(azim)
                y = h2_info.loc[:, 'hub y (m)']
                z = h2_info.loc[:, 'hub z (m)'] - .85 * h2_info.loc[:, 'r (m)'] * np.cos(azim)

                # Copy the PSDs for the direct and reflected signals per blade.
                psd_direct = np.sqrt(psd.copy())
                psd_reflect = np.sqrt(psd.copy())

                # Define the frequency list for the spectrogram.
                f = psd.index.to_numpy()

                # Loop over the time dimension.
                for t in h2_info.index:
                    # Set the source position.
                    src_pos = np.array((x.loc[t], y.loc[t], z.loc[t])).flatten()
                    # Calculate the ground reflection for this timestep
                    direct_term, reflect_term, direct_dist, reflect_dist = gnd_reflection(
                        f, sigma_e_dict[self['conditions']['grnd']], src_pos, np.array(obs_pos))
                    # Calculate the direct and reflected atmospheric absorption
                    direct_abs = atm_absorption(f, self['conditions']['humi'], self['conditions']['pres'],
                                                self['conditions']['temp'], direct_dist)
                    reflect_abs = atm_absorption(f, self['conditions']['humi'], self['conditions']['pres'],
                                                 self['conditions']['temp'], reflect_dist)

                    # Apply these correction spectra to the correct PSD.
                    psd_direct.loc[:, t] *= np.abs(direct_abs * direct_term).flatten()
                    psd_reflect.loc[:, t] *= np.abs(reflect_abs * reflect_term).flatten()

                # Add the direct signal to its list.
                sig_direct[blade - 1] = broadband_synthesis(psd_direct, fs=self['reconstruction']['fs'],
                                                            overlap=self['reconstruction']['overlap'])
                # Add the reflected signal to its list.
                sig_reflect[blade - 1] = broadband_synthesis(psd_reflect, fs=self['reconstruction']['fs'],
                                                             overlap=self['reconstruction']['overlap'])

            # Sum the signals of the blades to form the final signal.
            sig_final = np.sum(sig_direct, axis=0) + np.sum(sig_reflect, axis=0)

            # Set the full wav path for this case.
            wav_path = self.base_wav_path + f'_obs{obs}.wav'
            # Write to a wav file.
            spio.wavfile.write(wav_path, self['reconstruction']['fs'], sig_final)

            # Go to the next microphone position.
            obs += 1


class WinTAurProject:
    """
    Class to manage a full WinTAur lite project.

    Parameters
    ----------
    project_path: str | os.PathLike
        Path to the WinTAur Lite project folder.
    """
    def __init__(self, project_path: str | os.PathLike,
                 ) -> None:
        self.project_path = project_path
        self.case_names = [case.replace('.aurlite', '') for case in os.listdir(self.project_path)
                           if case.endswith('.aurlite')]
        self.cases = [WinTAurCase(self.project_path, case) for case in self.case_names]

    def run(self) -> None:
        """
        Run all WinTAur cases.
        """
        n_cases = len(self.case_names)
        print(f"Found {n_cases} {'case' if n_cases == 1 else 'cases'} in the project:")
        print(*[f'\t{ci}. {case}\n' for ci, case in enumerate(self.case_names)])
        run_all = input(f"Which case do you want to run (enter the number, or 'all'): ").lower()

        if run_all == 'all':
            for case in self.cases:
                print(f"Running case: '{case.case_name}'")
                case.run()
        else:
            print(f"Running case: '{self.cases[int(run_all)].case_name}'")
            self.cases[int(run_all)].run()


def main():
    """
    Main function to call from the run script.
    """
    project = input(f'Enter project path here: ')
    project = WinTAurProject(project)
    project.run()

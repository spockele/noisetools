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

from configobj import ConfigObj, flatten_errors, get_extra_values
from configobj.validate import Validator, VdtMissingValue

import scipy.interpolate as spint
import scipy.signal as spsig

from wetb import hawc2
import pandas as pd
import numpy as np

from typing import Literal
import warnings
import shutil
import os

from noisetools.wavfile import WavFile
import noisetools.hawc2 as h2

from .sound_reconstruction import broadband_synthesis, broadband_interpolation, broadband_phase, broadband_stft
from .propagation import propagation_single, propagation_multiple, source_intensity_scaling, atmospheric_absorption
from .propagation import sigma_e_dict, c


# Define the HAWC2 Path
HAWC2_PATH = os.path.join(os.getenv('APPDATA'), 'HAWC2 32-bit', 'HAWC2MB.exe')

# Define the WinTAurCase configspec.
configspec_path = os.path.join(os.path.dirname(__file__), 'configspec.aurlite')
configspec = ConfigObj(configspec_path, interpolation=False, list_values=False, _inspec=True)
# Create a configobj.validate.Validator instance.
validator = Validator()

__all__ = ['WinTAurProject', 'WinTAurCase', ]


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

    def __init__(self,
                 project_path: str | os.PathLike,
                 case_name: str | os.PathLike,
                 new: bool = False
                 ) -> None:
        self.project_path = project_path
        self.case_name = case_name
        # Define the path of this specific case.
        self.case_path: str = os.path.join(project_path, case_name + '.aurlite')
        self.wav_path = os.path.join(self.project_path, 'wav')
        # Initialise the ConfigObj class.
        if new:
            # From scratch.
            super().__init__(configspec=configspec, create_empty=True)
            self.filename = self.case_path
            self['mode'] = 'normal'
        else:
            # Read existing. (will start new one when it does not exist yet).
            super().__init__(self.case_path, configspec=configspec)
            self.validate_case()

    def __repr__(self) -> str:
        return f"<WinTAurCase: '{self.case_name}' in project '{self.project_path}'>"

    def validate_case(self, new: bool = False, ) -> None:
        """
        Function to do the validation of a new WinTAur case.
        """
        # Run the validation of the case file.
        validation = self.validate(validator, preserve_errors=True)

        self['hawc2_noise']['fname'] = self['hawc2_noise']['fname'] if self['hawc2_noise']['fname'] else self.case_name

        h2_noise_path = h2.noise_fname(self.project_path, self['hawc2_noise']['fname'], 1)
        # Check for HAWC2 output files.
        if not os.path.exists(h2_noise_path) and not self['hawc2_noise']['run'] and not new:
            raise FileNotFoundError(f"Case {self.case_name}, Section hawc2_noise, entry 'run': "
                                    f"No HAWC2 noise output found for this case. Set hawc2_noise.run to True.")

        # Go over the errors in the validation.
        for section, key, error in flatten_errors(self, validation):
            # If there is an actual Exception, change the message and raise it.
            if issubclass(type(error), Exception):
                msg = error.args[0]
                msg = f"Case {self.case_name}, Section {section}, entry '{key}': " + msg
                error.args = (msg,)
                raise error

            # If the error is a boolean, and it is False, a section entry is missing. Raise a VdtMissingValue.
            # Extra check for the hawc2_noise section, as this may not be required if hawc2_noise.run == False.
            elif isinstance(error, bool) and not (section[0] == 'hawc2_noise' and not self['hawc2_noise']['run']):
                if not error:
                    raise VdtMissingValue(
                        f"Case {self.case_name}, Section {section}, entry '{key}': no value provided.")

        # Initialise collection of warnings for extra values.
        extra_warn = []
        # Get the extra entries outside the configspec.
        extra_values = get_extra_values(self, )
        # Loop over these extra entries.
        for section, key in extra_values:
            extra_warn.append(
                f"Case {self.case_name}, Section {list(section)}, entry '{key}': this entry is not used by WinTAur.", )

        # Raise a VdtMissingValue in case no observers are defined.
        if not self['observers']:
            raise VdtMissingValue(
                f"Case {self.case_name}, {self.case_path}: Section ['observers']: no observers defined.")

        # Only after that, warn the user of extra entries in the case file.
        for warn_msg in extra_warn:
            warnings.warn(warn_msg, category=UserWarning, stacklevel=2)

    @staticmethod
    def process_matrix_observers(observers: list[int] | None, ) -> str | None:
        """

        Parameters
        ----------
        observers

        Returns
        -------

        """
        if isinstance(observers, list):
            return ';'.join(str(obs) for obs in observers)
        else:
            return None

    def generate_matrix(self,
                        labels: list[str],
                        turb: Literal['weak', 'medium', 'strong'] | Literal[0, 1] | list[Literal['weak', 'medium', 'strong'] | Literal[0, 1]] = 1,
                        grnd: Literal['snow', 'forest', 'grass', 'dirt_roadside', 'dirt', 'asphalt', 'concrete', 'perfect', 'absorb'] | list[Literal['snow', 'forest', 'grass', 'dirt_roadside', 'dirt', 'asphalt', 'concrete', 'perfect', 'absorb']] = 'grass',
                        mode: Literal['point', 'distribute', 'constant'] | list[Literal['point', 'distribute', 'constant']] = 'distribute',
                        n_sources: int | list[int] = 31,
                        observers: list[int] | None | list[list[int] | None] = None,
                        mech: Literal['Total', 'TI', 'TE', 'ST', 'TP'] | list[Literal['Total', 'TI', 'TE', 'ST', 'TP']] = 'Total',
                        ):
        """

        Parameters
        ----------
        labels
        turb
        grnd
        mode
        n_sources
        observers
        mech

        Returns
        -------

        """
        self['mode'] = 'matrix'
        self.write()

        if isinstance(observers, list) and len(observers) == len(labels):
            obs_in = observers
            observers = list()
            for obs in obs_in:
                observers.append(self.process_matrix_observers(obs))
        else:
            observers = len(labels) * [self.process_matrix_observers(observers), ]

        params = {'turb': turb, 'grnd': grnd, 'mode': mode, 'n_sources': n_sources, 'observers': observers,
                  'mech': mech, }

        try:
            matrix = pd.DataFrame(params, index=labels)
            matrix.to_csv(f'{self.project_path}/{self.case_name}_matrix.csv')

            return matrix

        except ValueError:
            for pname, param in params.items():
                if isinstance(param, list):
                    if pname != 'observers' and len(param) != len(labels):
                        raise ValueError(f'Length of parameter list `{pname}` does not match length of label list.')

    def load_matrix(self) -> tuple[pd.DataFrame, dict[str, list]]:
        """

        Returns
        -------

        """
        matrix = pd.read_csv(f'{self.project_path}/{self.case_name}_matrix.csv',
                             index_col=0
                             )

        observers = {}

        for label in matrix.index:
            observers[label] = [obs for obs in str(matrix.loc[label, 'observers']).split(';')]
            matrix.drop('observers', axis='columns')

        return matrix, observers

    def _hawc2_noise(self) -> None:
        """
        Run the HAWC2 noise simulation for this case.
        """
        # Set the paths of the HAWC2 model and htc file.
        model_path: str = os.path.abspath(self.project_path)
        htc_path: str = os.path.join(model_path, self['hawc2_noise']['base_htc'])
        htc_outpath = os.path.join(model_path, 'htc', f'{self['hawc2_noise']['fname']}.htc')

        # If the noise store file already exist, ask if the aero-elastic simulation should be run again.
        if os.path.exists(os.path.join(model_path, 'res', f'{self['hawc2_noise']['fname']}_noise_store.dat')):
            print(f'\tHAWC2 noise_store already exist for this case!')
            run_aero = input(f'\tDo you want to re-run the full HAWC2 noise simulation (y/n)? ').lower()
            print()
        else:
            run_aero = 'yes'

        run_aero = run_aero in ('yes', 'y', 'true', '1')

        # Check if the aero-acoustic post-processing results already exist.
        if os.path.exists(h2.fname_hawc2_noise_psd(model_path, f'{self['hawc2_noise']['fname']}', 1)) and not run_aero:
            # Ask if the simulation should be run again.
            print(f'\tHAWC2 noise results already exist for this case!')
            run_noise = input(f'\tDo you want to re-run the aero-acoustic post-processing (y/n)? ').lower()
            print()
        else:
            run_noise = 'yes'

        run_noise = run_aero or run_noise in ('yes', 'y', 'true', '1')

        # If not, quit this function.
        if not (run_aero or run_noise):
            return

        # Load the base htc file.
        base_htc = hawc2.HTCFile(filename=htc_path, modelpath=model_path)
        # Create the new htc file
        htc = hawc2.HTCFile(modelpath=model_path)

        # Remove the sections of the htc file.
        del htc.simulation
        del htc.wind
        del htc.output

        # Limit initial wind speed with a ramp up if necessary
        wsp = min(round(self['hawc2_noise']['ws'], 3), 10.)
        ramp_wsp = max(round(self['hawc2_noise']['ws'] - wsp, 3), 0.)

        # Add 30 seconds for the wind speed ramp up.
        if ramp_wsp > 0.:
            self['hawc2_noise']['time'] = [t + 30. for t in self['hawc2_noise']['time']]

        # Add the simulation section.
        htc.add_section(section_name='simulation',
                        members={'time_stop': self['hawc2_noise']['time'][1],
                                 'solvertype': 1,
                                 'on_no_convergence': 'continue',
                                 'logfile': f'./log/{self['hawc2_noise']['fname']}.log',
                                 }
                        )
        htc.simulation.add_section(section_name='newmark',
                                   members={'deltat': self['hawc2_noise']['simulation_dt']}
                                   )

        # Add the turbine structure definition.
        htc.add_section(section_name=base_htc.new_htc_structure.section_name,
                        section=base_htc.new_htc_structure.copy()
                        )

        # Determine the methods used in the wind section.
        turb_method = base_htc.wind.turb_format.values[0]
        tower_shadow_method = base_htc.wind.tower_shadow_method.values[0]

        # Redo the wind section with data relevant to current interval.
        htc.add_section(section_name='wind',
                        allow_duplicate=True,
                        members={'wsp': wsp,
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

        if ramp_wsp > 0.:
            htc.wind.add_line(name='wind_ramp_abs', values=[15., 30., 0., ramp_wsp])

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
        htc.add_section(section_name='aero', section=base_htc.aero.copy())

        # Ensure the selected distribution of the correct number of aerodynamic calculation points.
        del htc.aero.aerosections
        del htc.aero.aero_distribution

        htc.aero.add_line(name='aerosections', values=[self['hawc2_noise']['aerosections'], ])
        htc.aero.add_line(name='aero_distribution', values=[self['hawc2_noise']['aero_distribution'], ])

        del htc.aero.ae_filename
        del htc.aero.ae_sets

        htc.aero.add_line(name='ae_filename', values=[self['hawc2_noise']['ae_filename'], ])
        htc.aero.add_line(name='ae_sets', values=3 * [self['hawc2_noise']['ae_set'], ])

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
                                      'output_filename': self['hawc2_noise']['fname'],
                                      }
                             )

        # Initialise a mapping of the microphone number to the name given in the input file.
        mapping = pd.DataFrame(index=pd.Index([], name='mic'), columns=['name', 'x', 'y', 'z'])
        # Add the noise observation points to the htc file.
        for obs in sorted(self['observers'].keys()):
            htc.aero.aero_noise.add_line('xyz_observer', self['observers'][obs]['pos'], comments='')
            mapping.loc[obs, :] = [self['observers'][obs]['name'], *self['observers'][obs]['pos']]

        # Save the microphone name mapping to the microphones folder.
        if not os.path.isdir(f'{self.project_path}/microphones'):
            os.mkdir(f'{self.project_path}/microphones')

        mapping.to_csv(f'{self.project_path}/microphones/{self['hawc2_noise']['fname']}.csv')

        # Add the dll section
        htc.add_section(section_name='dll', section=base_htc.dll)

        # Create a new output section.
        htc.add_section(section_name='output', )
        # Change the name of the output files.
        htc.output.filename = f'./res/{self['hawc2_noise']['fname']}'
        # Add the time vector.
        htc.output.add_sensor('general', 'time')

        # Add output to define the blade station position closest to the virtual source position.
        # Define the virtual source position.
        r_virtual_source = self['propagation']['source_rr'] * self['propagation']['rotor_diameter'] / 2
        r_virtual_source -= self['propagation']['hub_diameter'] / 2
        # MAKE SURE THESE ARE THE FIRST OUTPUTS AFTER TIME, otherwise this will break the logic in the auralisation.
        for blade in range(1, 3 + 1):
            for xyz in range(1, 3 + 1):
                htc.output.add_sensor('aero', 'position', [3, blade, xyz, r_virtual_source])

        # Add blade position tracking to the HAWC2 output for the distributed source correction model.
        for blade in range(1, 3 + 1):
            for xyz in range(1, 3 + 1):
                for station in self.blade_stations:
                    htc.output.add_sensor('aero', 'position', [3, blade, xyz, station])

        # Add extra aerodynamic outputs to be able to check later.
        htc.output.add_sensor('aero', 'omega', [])
        htc.output.add_sensor('aero', 'torque', [])
        htc.output.add_sensor('aero', 'power', [])
        htc.output.add_sensor('aero', 'thrust', [])
        htc.output.add_sensor('aero', 'lambda', [])
        htc.output.add_sensor('wind', 'free_wind', [1, 0, 0, -self['hawc2_noise']['hub_height']])

        # Save the htc file
        htc.save(htc_outpath)
        # Run HAWC2 simulations.
        # Make sure there is a '.\res' directory in the HAWC2 model folder.
        if not os.path.exists(os.path.join(model_path, 'res')):
            os.mkdir(os.path.join(model_path, 'res'))

        # Fail-safe against running HAWC2 again.
        if run_aero:
            # Run the HAWC2 simulation in noise mode 2.
            htc.aero.aero_noise.noise_mode = 2
            try:
                print(f'\tRunning HAWC2 aeroelastic simulation...')
                htc.simulate(HAWC2_PATH)
            except Exception as e:
                print(f'\tCaught exception when running HAWC2 noise simulation:\n{e}\nContinuing...\n')

        # Fail-safe against running HAWC2 again.
        if run_noise:
            # Run the HAWC2 simulation in noise mode 3.
            htc.aero.aero_noise.noise_mode = 3
            try:
                print(f'\tRunning HAWC2 aeroacoustic post-processing...')
                htc.simulate(HAWC2_PATH)
            except Exception as e:
                print(f'\tCaught exception when running HAWC2 noise simulation:\n{e}\nContinuing...\n')

        # Remove SPL output files, since they are not required for WinTAur Lite.
        if self['hawc2_noise']['rm_spl_files']:
            res_path = os.path.join(self.project_path, 'res')
            spl_files = [fname for fname in os.listdir(res_path) if 'spl' in fname and self['hawc2_noise']['fname'] in fname]
            for fname in spl_files:
                os.remove(os.path.join(res_path, fname))

    @property
    def blade_stations(self) -> np.ndarray:
        # Define the HAWC2 aerodynamic calculation points in r/R, following a cosine distribution.
        base_stations = np.linspace(0, 1, self['hawc2_noise']['aerosections'], dtype=float)

        if self['hawc2_noise']['aero_distribution'] == 'cosine':
            blade_stations = .5 * (1 - np.cos(np.pi * base_stations))
        elif self['hawc2_noise']['aero_distribution'] == 'linear':
            blade_stations = base_stations

        # Convert calculation points to radial positions.
        blade_stations *= (self['propagation']['rotor_diameter'] - self['propagation']['hub_diameter']) / 2
        blade_stations = np.round(blade_stations, 2)

        return blade_stations

    def run_obs(self,
                obs: str,
                obs_pos: tuple[float, float, float],
                matrix_ref: bool = False,
                label: str | None = None,
                variation: pd.Series | None = None,
                ):
        """
        Run an auralisation case at a specified observer location.

        Parameters
        ----------

        """
        if (variation is not None) and (label is None):
            raise ValueError('Parameter label should be defined when parameter variation is defined.')

        # Matrix overwrite for the propagation turbulence.
        turb = self['conditions']['turb'] if variation is None else variation['turb']
        # First preparation of the turbulence input
        if turb in ('weak', 'medium', 'strong'):
            turb: tuple[float, float] = (max(min(abs(obs_pos[2]), 9.), 1.),
                                         {'weak': 1e-6, 'medium': 1e-5, 'strong': 1e-4}[turb]
                                         )

        elif turb in (0, 1, '0', '1'):
            turb: Literal[0, 1] = int(turb)

        # Set the atmospheric parameters for the atmospheric absorption model.
        atmosphere = (self['conditions']['humi'], self['conditions']['pres'], 273.15 + self['conditions']['temp'])

        # Matrix overwrite for the ground material.
        grnd = self['conditions']['grnd'] if variation is None else variation['grnd']

        # Matrix overwrite for the noise generation mechanism.
        mech = self["reconstruction"]["mech"] if variation is None else variation['mech']
        # Create the list of noise generation mechanisms to auralise.
        if mech == 'All':
            # Tip noise is not auralised, because it is not calculated in HAWC2.
            mechanisms = ['Total', 'TI', 'TE', 'ST', ]
        else:
            mechanisms = [mech, ]


        # Set the reconstruction sampling frequency.
        fs = self['reconstruction']['fs']
        overlap = self['reconstruction']['overlap']

        # Create an STFT instance that reflects the timestep of the HAWC2 simulation.
        stft = spsig.ShortTimeFFT.from_window('hann', fs, fs // 10, fs // 20,
                                              fft_mode='onesided2X', scale_to='psd'
                                              )

        print(f'\t - Reading simulation data.')
        # Read the HAWC2 simulation output.
        _, dat = h2.read_res(self.project_path, f'./res/{self['hawc2_noise']['fname']}', )

        # Matrix overwrite for the propagation mode.
        mode = self['propagation']['mode'] if variation is None else variation['mode']

        if mode == 'distribute':
            # Define the final index of where to find the aerosection positions.
            #  9 indices to skip, then 3 blades, xyz coordinates, and the number of calculation points.
            rr_idx = 9 + 3 * 3 * self['hawc2_noise']['aerosections']

            # Extract the operational data.
            operational_data = dat.iloc[:, rr_idx:].copy(deep=True)

            # Set the radii for the distributed sources.
            r = np.linspace(0, (self['propagation']['rotor_diameter'] - self['propagation']['hub_diameter']) / 2,
                            num=self['propagation']['n_sources'] if variation is None else variation['n_sources']
                            )

            ae_filename = os.path.join(self.project_path, self['hawc2_noise']['ae_filename'])
            # Separate and structure the blade station positions.
            dat = dat.iloc[:, 9:rr_idx]
            dat.columns = pd.MultiIndex.from_product([[1, 2, 3], ['x', 'y', 'z'], self.blade_stations, ],
                                                     names=['blade', 'coo', 'r', ]
                                                     )

            # Create an empty, structured DataFrame for the interpolated source positions.
            source_pos = pd.DataFrame(None, dtype=float,
                                      index=dat.index.copy(deep=True),
                                      columns=pd.MultiIndex.from_product([[1, 2, 3], ['x', 'y', 'z'], r, ],
                                                                         names=['blade', 'coo', 'r', ]
                                                                         )
                                      )

            # Interpolate the blade station coordinates to the point source coordinates.
            for blade in (1, 2, 3):
                for coo in ('x', 'y', 'z'):
                    source_pos.loc[:, (blade, coo)] = spint.make_interp_spline(dat.loc[:, (blade, coo)].columns,
                                                                               dat.loc[:, (blade, coo)].values,
                                                                               k=1, axis=1
                                                                               )(r)

        elif mode == 'point':
            # Create a structured DataFrame for the point source positions.
            source_pos = pd.DataFrame(dat.iloc[:, :9].values, dtype=float,
                                      index=dat.index.copy(deep=True),
                                      columns=pd.MultiIndex.from_product([[1, 2, 3], ['x', 'y', 'z'], ],
                                                                         names=['blade', 'coo', ]
                                                                         )
                                      )

        # Load the noise file.
        h2_noise: pd.DataFrame = h2.read_psd(self.project_path, self['hawc2_noise']['fname'], int(obs),
                                             start_at='hawc2',
                                             )

        for mechanism in mechanisms:
            print(f'\t - Auralising {mechanism} noise')

            # Set up the random number generator
            rng = np.random.default_rng(self['reconstruction']['seed'])

            sig_final = []
            # Loop over the three blades
            for blade in (1, 2, 3):
                # Extract the specific PSD for this blade
                psd = h2.extract_psd(h2_noise, f'Blade {blade}', mechanism)

                sig = broadband_synthesis(np.sqrt(psd), rng=rng, fs=fs, overlap=overlap)

                t_idx = np.round(stft.t(sig.size) + psd.columns[0], 2)

                propagation_correction = pd.DataFrame(None, dtype=float,
                                                      index=pd.Index(stft.f, name='f'),
                                                      columns=pd.Index(t_idx, name='t'),
                                                      )

                if mode == 'distribute':
                    for ti, t in enumerate(t_idx):
                        pn0_p0 = source_intensity_scaling(r,
                                                          operational_data.loc[t, 'Omega'],
                                                          operational_data.loc[t, 'WSP gl. coo.,Vy'],
                                                          self['propagation']['hub_diameter'] / 2,
                                                          ae_filename,
                                                          self['hawc2_noise']['ae_set'],
                                                          )

                        src_pos = (source_pos.loc[t, (blade, 'x')].values,
                                   source_pos.loc[t, (blade, 'y')].values,
                                   source_pos.loc[t, (blade, 'z')].values,
                                   )

                        p_p0, ps_p0 = propagation_multiple(stft.f[1:], sigma_e_dict[grnd],
                                                           src_pos, obs_pos,
                                                           np.sqrt(pn0_p0 / sum(pn0_p0)),
                                                           coherence_loss=turb,
                                                           atmosphere=atmosphere,
                                                           )

                        propagation_correction.iloc[1:, ti] = np.sqrt(p_p0 / ps_p0)

                        if ti and t % 5. == 0:
                            print(f'\t\t[Blade {blade}] {round(t - t_idx[0], 3)} s')

                elif mode == 'point':
                    src_pos = (source_pos.loc[t_idx, (blade, 'x')].values.flatten(),
                               source_pos.loc[t_idx, (blade, 'y')].values.flatten(),
                               source_pos.loc[t_idx, (blade, 'z')].values.flatten(),
                               )

                    p1, p2, r1, r2 = propagation_single(stft.f[1:], sigma_e_dict[grnd],
                                                        src_pos, obs_pos,
                                                        coherence_loss=turb,
                                                        atmosphere=atmosphere,
                                                        )

                    propagation_correction.iloc[1:, :] = (np.abs(p1 / r1 + p2 / r2) * r1).T

                elif mode == 'constant':
                    propagation_correction.loc[:, :] = 10 ** (self['propagation']['constant'] / 20)

                propagation_correction.iloc[0, :] = propagation_correction.iloc[1, :]

                x_stft = stft.stft(sig)
                x_stft = x_stft * propagation_correction.values
                sig_final.append(stft.istft(x_stft))

            sig_final = np.sum(np.array(sig_final), axis=0)
            sig_final = sig_final - np.mean(sig_final)

            # Set the full wav path for this case, and write to a wav file.
            if self['mode'] == 'normal' or matrix_ref:
                wav_path = f'{self.wav_path}/{self.case_name}_mic{obs}_{mechanism}.wav'.replace('_Total', '')
                # Store as 32-bit file in normal mode.
                WavFile.from_one_channel(wav_path, sig_final, self['reconstruction']['fs']).write(overwrite=True)

            elif self['mode'] == 'matrix':
                wav_path = f'{self.wav_path}/{self.case_name}/mic{obs}_{label}.wav'
                wav = WavFile.from_one_channel(wav_path, sig_final, self['reconstruction']['fs'])
                # Store as 16-bit file in matrix mode to save storage.
                wav.write(overwrite=True, pcm='s16')


    def run(self):
        """

        """
        # Run HAWC2 if so desired by the input file.
        if self['hawc2_noise']['run']:
            self._hawc2_noise()

        # Create the wav file output folder in the project directory.
        if not os.path.exists(self.wav_path):
            os.mkdir(self.wav_path)

        # Always auralise the case defined in the input file.
        for obs, observer in self['observers'].items():
            print(f'\tAuralising noise at observer position {obs}.')
            self.run_obs(obs, tuple(observer['pos']), matrix_ref=True)
            print()

        # Run the matrix variations if the case mode is set to 'matrix'.
        if self['mode'] == 'matrix':
            # Create a folder for the matrix variation wav files.
            if not os.path.exists(f'{self.wav_path}/{self.case_name}'):
                os.mkdir(f'{self.wav_path}/{self.case_name}')

            # Load the variation matrix.
            matrix, observers = self.load_matrix()

            # Loop over the labels of the matrix variations.
            for label in matrix.index:
                print(f'\tAuralising matrix variation `{label}`.')

                # Auralise this matrix variation for all observer positions that are listed in the matrix entry.
                for obs, observer in self['observers'].items():
                    print(f'\t> Observer position {obs}.')
                    # Skip existing WAV files.
                    if os.path.exists(f'{self.wav_path}/{self.case_name}/mic{obs}_{label}.wav'):
                        print(f'\t - Already exists. Skipped.')
                    # Run case.
                    elif obs in observers[label] or observers[label][0] == 'nan':
                        self.run_obs(obs, tuple(observer['pos']), False, label, matrix.loc[label])
                    # Or skip if it is not in the matrix.
                    else:
                        print(f'\t - Not in Matrix. Skipped.')

                print()


class WinTAurProject:
    """
    Class to manage a full WinTAur lite project.

    Parameters
    ----------
    project_path: str | os.PathLike
        Path to the WinTAur Lite project folder.

    """
    def __init__(self,
                 project_path: str | os.PathLike,
                 new: bool = False,
                 ) -> None:
        self.project_path = project_path

        if new:
            if not os.path.exists(self.project_path):
                os.mkdir(self.project_path)
            else:
                new = input(f'Project with path `{self.project_path}` already exists.\n'
                            f'Do you want to overwrite this project with a new one (y/n)? '
                            )
                if new.lower() in ('yes', 'y', 'true', '1'):
                    shutil.rmtree(self.project_path)
                    os.mkdir(self.project_path)

                else:
                    print(f'Aborted creation of new project with path `{self.project_path}`')
                    return

            self.case_names = []

        elif not os.path.exists(self.project_path):
            raise FileNotFoundError(f'Project path {self.project_path} does not exist.')

        else:
            self.case_names = [case.replace('.aurlite', '') for case in os.listdir(self.project_path)
                               if case.endswith('.aurlite')]

        required_dirs = ['htc', 'log', 'res', 'turb', ]
        for required_dir in required_dirs:
            if not os.path.isdir(os.path.join(self.project_path, required_dir)):
                os.mkdir(os.path.join(self.project_path, required_dir))

    def load_case(self,
                  case_name: str
                  ) -> WinTAurCase:
        """
        Load a WinTAur case from this project using the case name.

        Parameters
        ----------
        case_name: str | os.PathLike
            Name of the case file as a path relative to the project folder. Without the .aurlite file extension.

        Returns
        -------
        The case connected to the given case name.

        """
        return WinTAurCase(self.project_path, case_name)

    def run(self) -> None:
        """
        Run all WinTAur cases in a WinTAurProject.
        """
        n_cases = len(self.case_names)
        print(f"Found {n_cases} {'case' if n_cases == 1 else 'cases'} in the project:")
        print(*[f'\t{ci}. {case}\n' for ci, case in enumerate(self.case_names)])

        run_all = input(f"Which case(s) do you want to run? "
                        f"Enter the number(s) separated by spaces, or 'all': "
                        ).lower()
        cases = self.case_names if run_all == 'all' else [self.case_names[int(run_nr)] for run_nr in run_all.split(' ')]

        for case in cases:
            print(f'Running case: {case}')
            self.load_case(case).run()

    def new_case(self,
                 case_name: str,
                 rotor_diameter: float,
                 hub_diameter: float,

                 observers: tuple[tuple[str, float, float, float]],

                 temp: float = 15.,
                 pres: float = 101325.,
                 dens: float = 1.225,
                 humi: float = 80.,
                 turb: Literal['weak', 'medium', 'strong', '0', '1'] = '1',
                 grnd: Literal['snow', 'forest', 'grass', 'dirt_roadside', 'dirt', 'asphalt', 'concrete', 'plywood'] = 'grass',

                 run: bool = False,
                 fname: str | None = None,
                 base_htc: str | None = None,
                 rm_spl_files: bool = True,

                 time: tuple[float, float] | None = None,
                 simulation_dt: float = .01,
                 noise_dt: float = .5,

                 hub_height: float | None = None,

                 ws: float | None = None,
                 ti: float | None = None,
                 shear: tuple[int, float] = (3, 0.2),
                 wdir: tuple[float, float, float] = (0., 0., 0.),
                 z0: float = 1.0,

                 bldata: str | None = None,
                 ae_filename: str | None = None,
                 ae_set: int = 1,
                 aerosections: int = 30,
                 aero_distribution: Literal['linear', 'cosine'] = 'cosine',

                 mode: Literal['point', 'distribute', 'constant'] = 'distribute',
                 constant: float = 0.,
                 source_rr: float= 0.85,
                 n_sources: int = 31,

                 seed: int = 123456,
                 mech: Literal['Total', 'TI', 'TE', 'ST', 'TP', 'All'] = 'Total',
                 fs: int = 48000,
                 overlap: int = 3
                 ) -> WinTAurCase:
        """
        Creates a new case in this project.

        Parameters
        ----------
        case_name: str | os.PathLike
            Name of the case file as a path relative to the project folder. Without the .aurlite file extension.

        rotor_diameter: float
            Rotor diameter of the wind turbine used to calculate the propagation effects. Always required to enable
            compatibility between multiple auralisations from the same HAWC2 results!
        hub_diameter: float
            Rotor hub diameter of the wind turbine used to calculate the propagation effects. Always required to enable
            compatibility between multiple auralisations from the same HAWC2 results!

        observers: tuple[tuple[str | float]]
            List of observation points in the HAWC2 global coordinate system.
            Each point is a list containing: [name string, x, y, z].

        [conditions] Parameters

        temp: float, optional (default = 15.)
            Atmospheric temperature used for atmospheric attenuation.
            Default value  is ISA temperature at 0m [1]_ .
        pres: float, optional (default = 101325.)
            Atmospheric pressure used for atmospheric attenuation and HAWC2.
            Default value  is ISA pressure at 0m [1]_ .
        dens: float, optional (default = 1.225)
            Atmospheric density used for atmospheric attenuation and HAWC2.
            Default value is ISA density at 0m [1]_ .
        humi: float, optional (default = 80.)
            Atmospheric relative humidity used for atmospheric attenuation
            Default value is based on KNMI climate information [2]_ .
        turb:
            Parameter to set the coherence loss modelling to account for the turbulent atmosphere. There are three options:
              1) String value 'weak', 'medium' or 'strong' setting the fluctuating index of refraction of the
                turbulence to 1e-6, 1e-5 and 1e-4, respectively. The turbulence length scale will be set based
                on the microphone height, as per Arntzen [4]_.
              2) Integer 0: applies full coherence loss (T=0) to the ground effect. Effectively reduces the ground effect to
                p / p0 = 1 / r1 + |Q| / r2
              3) Integer 1: no coherence loss is modelled (T=1). Models the ground effect as
                p / p0 = exp(ikr1) / r1 + Q exp(ikr2) / r2
        grnd: Literal['snow', 'forest', 'grass', 'dirt_roadside', 'dirt', 'asphalt', 'concrete', 'plywood'], optional (default = 'grass')
            Ground type used for the ground effect calculation.

        [hawc2_noise] Parameters

        run: bool, optional (default = False)
            Indication to run the HAWC2 simulation.
        fname: str, optional (default = None)
            Optional filename for the HAWC2 output files, different from case_name.
            Intended for cases where one HAWC2 simulations is used for multiple auralisations.
        base_htc: str, optional (default = None)
            Name of the base htc input file, which defines the turbine structure, aerodynamics, and control.
            Required parameter when ``[hawc2_noise] run=True``.
        rm_spl_files: bool, optional (default = True)
            Triggers the removal of unused SPL output files from HAWC2 aero_noise.

        time: tuple[float, float], optional (default = None)
            Start and end time for the HAWC2 noise calculations.
            Required parameter when ``[hawc2_noise] run=True``.
        simulation_dt: float, optional (default = 0.01)
            Time step for the HAWC2 turbine aeroelastic simulation.
            Optional parameter when ``[hawc2_noise] run=True``.
        noise_dt: float, optional (default = 0.5)
            Time step for the HAWC2 turbine noise calculations.
            Optional parameter when ``[hawc2_noise] run=True``.

        hub_height: float, optional (default = None)
            Hub height of the wind turbine.
            Required parameter when ``[hawc2_noise] run=True``.

        ws: float, optional (default = None)
            Mean wind speed for the HAWC2 simulation.
            Required parameter when ``[hawc2_noise] run=True``.
        shear: tuple[int, float], optional (default = (3, 0.2))
            Wind shear parameters (see HAWC2 manual (wind -> shear_format) for more information [3]_).
            Optional parameter when ``[hawc2_noise] run=True``.
        wdir: tuple[float, float, float], optional (default = (0., 0., 0.)
            Wind direction input (see HAWC2 manual (wind -> windfield_rotations) for more information [3]_).
            Optional parameter when ``[hawc2_noise] run=True``.
        ti: float, optional (default = None)
            Turbulence intensity in percent for the HAWC2 simulation.
            Required parameter when ``[hawc2_noise] run=True``.
        z0: float, optional (default = None)
            Blade surface roughness z0 (see HAWC2 manual (aero_noise -> surface_roughness) for more information [3]_).
            Required parameter when ``[hawc2_noise] run=True``.

        bldata: str, optional (default = None)
            Filename of the boundary layer data file, relative to the project path.
            Required parameter when ``[hawc2_noise] run=True``.
        ae_filename: str, optional (default = None)
            Filename of the aerodynamic definition of the wind turbine blade.
        ae_set: int, optional (default = 1)
            Number of the aerodynamic definition to use inside the definition file.
        aerosections: int, optional (default = 30)
            Defines the number of HAWC2 aerodynamic calculation points.
        aero_distribution: Literal['linear', 'cosine'], optional (default = 'cosine')
            Distribution method of HAWC2 aerodynamic calculation points

        [propagation] parameters

        mode: Literal['point', 'distribute', 'constant'], optional (default = 'point')
            Mode selector for the propagation effects calculation
                - point: uses a single point source per blade. This mode uses ``source_rr`` to set the position of
                    the point source.
                - distribute: uses an assumed source power distribution with multiple point sources. This mode uses
                    ``n_sources`` to set the number of point sources to use.
                - constant: bypasses the propagation code and adds a flat amplification of ``constant`` decibels.
        constant: float, optional (default = 0.)
            Defines in decibel the flat amplification when ``mode='constant'``.
        source_rr: float, optional (default = 0.85)
            Location of the virtual source to calculate the propagation corrections. This defined in terms of r/R.
        n_sources: int, optional (default = 31)
            Number of point sources used when ``mode='distribute'``.

        [reconstruction] parameters

        seed: int, optional (default = 123456)
            Seed for the random phase in the signal reconstruction. Should be integer larger than or equal to 0.
        mech: Literal['All', 'TI', 'TE', 'ST', 'TP', 'Full'], optional (default = 'All')
	        Defines the noise generation mechanism(s) to auralise ('All', 'TI', 'TE', 'ST', 'TP', 'Full').
        fs: int, optional (default = 48000)
            Sampling frequency of the output wav files.
        overlap: int, optional (default = 3)
            Amount of overlap in the inverse short-time Fourier transform.

        References
        ----------
        .. [1] International Organisation for Standardisation (ISO), ‘Standard Atmosphere’, Geneva, Switzerland,
            International Standard ISO 2533:1975, May 1975.
        .. [2] Koninklijk Nederlands Meteorologisch Instituut (KNMI), ‘KNMI - Klimaatviewer’. Accessed: Nov. 13, 2024.
            [Online]. Available: https://www.knmi.nl/klimaat-viewer/kaarten/
        .. [3] T. J. Larsen and A. M. Hansen, ‘How 2 HAWC2, the user’s manual’, DTU, Department of Wind Energy,
            Roskilde, Denmark, Technical Report Risø-R-1597(ver. 13.0)(EN), May 2023. Accessed: Jan. 31, 2023.
            [Online]. Available: http://tools.windenergy.dtu.dk/HAWC2/manual/
        .. [4] M. Arntzen and D. G. Simons, ‘Ground Reflection with Turbulence Induced Coherence Loss in Flyover
            Auralization’, International Journal of Aeroacoustics, vol. 13, no. 5–6, pp. 449–462, Oct. 2014,
            doi: 10.1260/1475-472X.13.5-6.449.
        """
        # Create the new Case instance.
        new_case = WinTAurCase(self.project_path, case_name, new=True)

        # Add the conditions parameters.
        new_case['conditions'] = {}
        new_case['conditions']['temp'] = temp
        new_case['conditions']['pres'] = pres
        new_case['conditions']['dens'] = dens
        new_case['conditions']['humi'] = humi
        new_case['conditions']['turb'] = turb
        new_case['conditions']['grnd'] = grnd

        # Add the HAWC2 parameters.
        new_case['hawc2_noise'] = {}
        new_case['hawc2_noise']['run'] = run
        new_case['hawc2_noise']['fname'] = fname
        new_case['hawc2_noise']['base_htc'] = base_htc
        new_case['hawc2_noise']['rm_spl_files'] = rm_spl_files

        new_case['hawc2_noise']['time'] = time
        new_case['hawc2_noise']['simulation_dt'] = simulation_dt
        new_case['hawc2_noise']['noise_dt'] = noise_dt

        new_case['hawc2_noise']['hub_height'] = hub_height
        new_case['hawc2_noise']['ws'] = ws
        new_case['hawc2_noise']['shear'] = shear
        new_case['hawc2_noise']['wdir'] = wdir
        new_case['hawc2_noise']['ti'] = ti
        new_case['hawc2_noise']['z0'] = z0

        new_case['hawc2_noise']['bldata'] = bldata
        new_case['hawc2_noise']['ae_filename'] = ae_filename
        new_case['hawc2_noise']['ae_set'] = ae_set
        new_case['hawc2_noise']['aerosections'] = aerosections
        new_case['hawc2_noise']['aero_distribution'] = aero_distribution

        # Add the propagation parameters.
        new_case['propagation'] = {}
        new_case['propagation']['mode'] = mode
        new_case['propagation']['constant'] = constant
        new_case['propagation']['rotor_diameter'] = rotor_diameter
        new_case['propagation']['hub_diameter'] = hub_diameter
        new_case['propagation']['source_rr'] = source_rr
        new_case['propagation']['n_sources'] = n_sources

        # Add the observer locations.
        new_case['observers'] = {}
        for obs, observer in enumerate(observers):
            new_case['observers'][str(obs + 1)] = {}
            new_case['observers'][str(obs + 1)]['name'] = observer[0]
            new_case['observers'][str(obs + 1)]['pos'] = observer[1:4]

        # Add the reconstruction parameters.
        new_case['reconstruction'] = {}
        new_case['reconstruction']['seed'] = seed
        new_case['reconstruction']['mech'] = mech
        new_case['reconstruction']['fs'] = fs
        new_case['reconstruction']['overlap'] = overlap

        # Validate the case file. This will throw errors for invalid entries.
        new_case.validate_case(new=True)
        # Write the case file to disk.
        new_case.write()

        # Add the case to the project level lists.
        self.case_names.append(case_name)

        return new_case

def main():
    """
    Main function to call from the run script.
    """
    project = input(f'Enter project path here: ')
    project = WinTAurProject(project)
    project.run()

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

import scipy.interpolate as spint
import scipy.signal as spsig
from typing import Literal
import scipy.io as spio
from wetb import hawc2
import pandas as pd
import numpy as np
import h5py
import os

from noisetools.wavfile import WavFile
import noisetools.wintaur as wt
import noisetools.hawc2 as h2

from .sound_reconstruction import broadband_synthesis, broadband_interpolation, broadband_phase, broadband_stft
from .propagation import (propagation_single, propagation_multiple,
                          source_intensity_scaling, atmospheric_absorption,
                          sigma_e_dict, c,
                          )


HAWC2_PATH = os.path.join(os.getenv('APPDATA'), 'HAWC2 32-bit', 'HAWC2MB.exe')


class WinTAurCase(wt.WinTAurCase):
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
        for num, observer in enumerate(self['observers']):
            htc.aero.aero_noise.add_line('xyz_observer', observer['pos'], comments='')
            mapping.loc[num + 1, :] = [observer['name'], *observer['pos']]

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
                obs: int,
                observer: dict[str, str | list[float]],
                matrix_ref: bool = False,
                label: str | None = None,
                variation: pd.Series | None = None,
                ):
        """
        Run this auralisation case.
        """
        if (variation is not None) and (label is None):
            raise ValueError('Parameter label should be defined when parameter variation is defined.')

        # Matrix overwrite for the propagation turbulence.
        turb = self['conditions']['turb'] if variation is None else variation['turb']
        # First preparation of the turbulence input
        if turb in ('weak', 'medium', 'strong'):
            mu2: float = {'weak': 1e-6, 'medium': 1e-5, 'strong': 1e-4}[turb]
        else:
            mu2: Literal[0, 1] = int(turb)

        # Matrix overwrite for the humidity.
        humi = self['conditions']['humi'] if variation is None else variation['humi']
        # Set the atmospheric parameters for the atmospheric absorption model.
        atmosphere = (humi, self['conditions']['pres'], 273.15 + self['conditions']['temp'])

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

        # Define the final index of where to find the aerosection positions.
        rr_idx = (9 + 3 * 3 * self['hawc2_noise']['aerosections'])

        # Extract the operational data.
        operational_data = dat.iloc[:, rr_idx:].copy(deep=True)

        # Matrix overwrite for the propagation mode.
        mode = self['propagation']['mode'] if variation is None else variation['mode']

        if mode == 'distribute':
            # Set the radii for the distributed sources.
            r = np.linspace(0, (self['propagation']['rotor_diameter'] - self['propagation']['hub_diameter']) / 2,
                            num=self['propagation']['n_sources']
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

        mic = obs + 1
        obs_pos = observer['pos']

        # # Load the noise file.
        h2_noise: pd.DataFrame = h2.read_psd(self.project_path, self['hawc2_noise']['fname'], mic, start_at='hawc2', )

        if mu2 in (0, 1):
            turb = mu2
        else:
            l0: float = min(abs(obs_pos[2]), 9.)
            l0: float = max(l0, 1.)
            turb: tuple[float, float] = (l0, mu2)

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

            # Set the full wav path for this case.
            if self['mode'] == 'normal' or matrix_ref:
                wav_path = f'{self.base_wav_path}_mic{mic}_{mechanism}.wav'.replace('_Total', '')
            else:
                wav_path = f'{self.base_wav_path}_mic{mic}_{label}_{variation.name}.wav'

            # Write to a wav file.
            spio.wavfile.write(wav_path, self['reconstruction']['fs'], sig_final.astype(np.float32))

    def run(self):
        """

        """
        # Run HAWC2 if so desired by the input file.
        if self['hawc2_noise']['run']:
            self._hawc2_noise()

        # Create the wav file output folder in the project directory.
        if not os.path.exists(self.wav_path):
            os.mkdir(self.wav_path)


        if self['mode'] == 'normal':
            for obs, observer in enumerate(self['observers']):
                print(f'\tAuralising noise for observer position {obs + 1}.')
                self.run_obs(obs, observer)
                print()

        elif self['mode'] == 'matrix':
            if not os.path.exists(f'{self.project_path}/h5'):
                os.mkdir(f'{self.project_path}/h5')

            matrix = pd.read_csv(f'{self.project_path}/{self.case_name}_matrix.csv',
                                 index_col=0
                                 )
            matrix.loc[:, 'humi'] = matrix.loc[:, 'humi'].astype(float)

            observers = {}
            variations = {}
            for label in matrix.index:
                observers[label] = [obs for obs in str(matrix.loc[label, 'observers']).split(';')]
                col_all = matrix.columns.values[matrix.loc[label].values == 'All']

                if col_all:
                    param_variations = self.param_variations[col_all.item()]
                    row_repeat = np.tile(matrix.loc[label].values, (len(param_variations), 1))
                    row_repeat = pd.DataFrame(row_repeat, columns=matrix.columns)
                    row_repeat = row_repeat.drop('observers', axis='columns')
                    row_repeat.loc[:, col_all.item()] = param_variations
                    row_repeat = row_repeat.convert_dtypes()
                    variations[label] = row_repeat
                else:
                    variations[label] = pd.DataFrame(matrix.loc[[label]]).drop('observers', axis='columns')

            for obs, observer in enumerate(self['observers']):
                print(f'\tAuralising noise for observer position {obs + 1}.')
                self.run_obs(obs, observer, matrix_ref=True)
                store_h5 = np.any([str(obs + 1) in observers[label] or observers[label][0] == 'nan' for label in matrix.index])
                if store_h5:
                    with h5py.File(f'{self.project_path}/h5/{self.case_name}_mic{obs + 1}_.h5', 'w') as h5:
                        if self['reconstruction']['mech'] == 'All':
                            # Tip noise is not auralised, because it is not calculated in HAWC2.
                            mechanisms = ['Total', 'TI', 'TE', 'ST', ]
                        else:
                            mechanisms = [self['reconstruction']['mech'], ]

                        dat = []
                        for mechanism in mechanisms:
                            wav = WavFile(f'{self.base_wav_path}_mic{obs + 1}_{mechanism}.wav'.replace('_Total', ''))
                            dat.append(wav.sig)

                        dat = np.stack(dat).T
                        h5.create_dataset('Baseline', dat.shape, np.float32, dat,
                                          compression='gzip', compression_opts=6,
                                          )
                        h5['Baseline'].attrs.create('Mechanisms', mechanisms)
                        h5['Baseline'].attrs.create('Unit', 'Pa')

                        h5.create_dataset('Time', wav.time.shape, np.float32, wav.time.astype(np.float32),
                                          compression='gzip', compression_opts=6,
                                          )
                        h5['Time'].attrs.create('Unit', 's')

                        h5.attrs.create('Microphone position', observer['pos'])
                        h5.attrs.create('Sampling frequency', np.int32(self['reconstruction']['fs']))

                        print(f'\tAuralising matrix variations.')
                        for label in matrix.index:
                            if str(obs + 1) in observers[label] or observers[label][0] == 'nan':
                                dat = []
                                for idx in variations[label].index:
                                    print(f'\t{label} - {variations[label].loc[idx].name}')
                                    self.run_obs(obs, observer, False, label, variations[label].loc[idx])
                                    wav = WavFile(f'{self.base_wav_path}_mic{obs + 1}_{label}_{variations[label].loc[idx].name}.wav')
                                    dat.append(wav.sig)
                                    os.remove(f'{self.base_wav_path}_mic{obs + 1}_{label}_{variations[label].loc[idx].name}.wav')

                                dat = np.stack(dat).T
                                h5.create_dataset(label, dat.shape, np.float32, dat,
                                                  compression='gzip', compression_opts=6,
                                                  )
                                for param in variations[label].columns:
                                    h5[label].attrs.create(param, list(variations[label].loc[:, param].unique()))
                print()


class WinTAurProject(wt.WinTAurProject):
    def run(self) -> None:
        """
        Run all WinTAur cases in a WinTAurProject.
        """
        self.cases = [WinTAurCase(self.project_path, case) for case in self.case_names]
        n_cases = len(self.case_names)
        print(f"Found {n_cases} {'case' if n_cases == 1 else 'cases'} in the project:")
        print(*[f'\t{ci}. {case}\n' for ci, case in enumerate(self.case_names)])
        run_all = input(f"Which case(s) do you want to run (enter the number(s), or 'all'): ").lower()

        cases = self.cases if run_all == 'all' else [self.cases[int(run_nr)] for run_nr in run_all.split(' ')]

        for case in cases:
            print(f'Running case: {case.case_name}')
            case.run()


def main():
    """
    Main function to call from the run script.
    """
    # project = input(f'Enter project path here: ')
    # project = WinTAurProject(project)
    # project.run()

    # Temporary overwrite for testing purposes.
    case_name = 'aeronoise_test'
    print(f"Running case: {case_name}")
    case = WinTAurCase('nrel_test', case_name)
    case.run()

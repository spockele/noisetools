"""Preparation of the NTK dataset for HAWC2 noise simulations of the recorded intervals.
"""

# Copyright 2025 Josephine Pockelé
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

from noisetools.wintaur import WinTAurProject
from wetb.hawc2 import HTCFile
import scipy.io as spio
import pandas as pd
import numpy as np
import datetime
import math
import os


if __name__ == '__main__':
    fs = 35
    t_interval = 120
    mic_fs = {15: 50000, 23: 25000, }

    # Names and heights of the met mast sensors to be used for wind speed profile
    met_mast_sensors = {'ws_57': 57, 'ws_54s': 54, 'ws_45s': 45, 'ws_36s': 36,
                        'ws_sonic_345': 34.5, 'ws_27s': 27, 'ws_18s': 18,
                        }
    # column names of the SCADA data
    cols = ['hh', 'mm', 'ss', 'power', 'yaw', 'rotor_azimuth', 'rpm', 'ws_nacelle',
            'sstat', 'sheat', 'wsx_sonic_nacelle', 'wsy_sonic_nacelle', 'wsz_sonic_nacelle', 'temp_sonic_nacelle',
            'wdir_sonic_nacelle', 'ws_sonic_nacelle', 'wtilt_sonic_nacelle',
            'sstat_345', 'wsx_sonic_345', 'wsy_sonic_345', 'wsz_sonic_345', 'temp_sonic_345',
            'ws_sonic_345', 'wdir_sonic_345', 'wtilt_sonic_345',
            'DAU_1_STATUS', 'ws_57', 'ws_54n', 'ws_54s', 'ws_36n', 'ws_36s', 'tdiff_54_10', 'temp_54', 'pressure',
            'DAU_2_STATUS', 'ws_18n', 'ws_18s', 'ws_27s', 'ws_45s',
            ]

    # Coordinates of the microphones in the NTK measurements, as (E, -N, z).
    # Transform to HAWC2 coordinates: rotation by -yaw and inversion of y-axis
    microphones_ENz = [[  7.814,  44.3165, -.05],
                       [ 36.862,  25.8105, -.05],
                       [ 44.316,  -7.8145, -.05],
                       [ 25.811, -36.8615, -.05],
                       [  1.926, -43.5445, -.05],
                       [-36.862, -25.8105, -.05],
                       [-44.316,   7.8145, -.05],
                       [-25.811,  36.8615, -.05],
                       ]

    humidity = pd.read_csv('validation/humidity_roskilde_lfthvn_okt2015.csv', index_col=0, parse_dates=True)
    humidity.index = humidity.index.astype(np.int64) // 10**9

    # Load the base HTC file.
    base_htc = HTCFile(filename='ntk500-41/ntk_500_41_base.htc')

    # Initialise dataframe to store the time calibration of the intervals
    time_calibration = pd.DataFrame(index=pd.MultiIndex.from_tuples([(15, 0), (15, 1), (23, 0), (23, 1), (23, 2)]),
                                    columns=['start', 'stop']
                                    )

    # Prepare a dictionary for storing the names of the background noise wav files.
    bgn = {}

    # Loop over the two relevant dates.
    for dte in (15, 23):
        # Load the 35 Hz metmast/turbine data, file per file.
        dat = []
        for fname in os.listdir(f'validation/NTK_{dte}Oct2015/data_35Hz/'):
            if '.tim' in fname and ('20151015' in fname or '20151023' in fname):
                fpath = os.path.join(f'validation/NTK_{dte}Oct2015/data_35Hz/', fname)
                dat.append(np.fromfile(fpath, dtype=np.float32).reshape((fs * t_interval, -1)))

        # Merge the data from all files into one coherent pandas DataFrame.
        df = pd.DataFrame(np.concatenate(dat, axis=0),
                          columns=cols,
                          index=np.linspace(0, len(dat) * t_interval, fs * t_interval * len(dat), endpoint=False)
                          )

        # Update the units of pressure to Pa from hPa.
        df.loc[:, 'pressure'] = df.loc[:, 'pressure'] * 100
        # Add a column with the air density.
        df.loc[:, 'density'] = df.loc[:, 'pressure'] / (287. * (df.loc[:, 'temp_54'] + 273.15))

        # Determine the timesteps where the turbine is active (based on where the RPM > min(RPM)).
        # The RPM is never 0 in the data, probably due to the sensor, so this must be based on the lowest RPM level.
        t_active: np.ndarray[float] = df.loc[df['rpm'] > min(df['rpm'])].index.to_numpy()

        # Determine where discontinuities occur in the RPM activity of the turbine.
        # First, determine the time deltas between the timestamps (both the before and after) in the active time list.
        t_active_diff_upper: np.ndarray[float] = np.append(t_active[1:], t_active[-1] + 2. / fs) - t_active
        t_active_diff_lower: np.ndarray[float] = t_active - np.append(t_active[0] - 2. / fs, t_active[:-1])
        # Check for any time deltas where the difference is more than the delta t of the DataFrame.
        discontinuities: tuple[np.ndarray[bool], np.ndarray[bool]] = (
            t_active_diff_lower > 1./fs + .01, t_active_diff_upper > 1./fs + .01,
        )

        # Extract the timestamps of the discontinuities from the time where RPM > min(RPM).
        t_discon: tuple[np.ndarray[float], np.ndarray[float]] = (
            t_active[discontinuities[0]], t_active[discontinuities[1]],
        )

        # Loop over the discontinuities.
        for ii, _ in enumerate(t_discon[1]):
            print(f'{dte}_interval{ii}: {round(t_discon[0][ii], 2)} <= t <= {round(t_discon[1][ii], 2)}')

            # Extract the data for the current interval between discontinuities.
            df_interval = df.loc[(t_discon[0][ii] <= df.index) & (df.index <= t_discon[1][ii])].copy(deep=True)
            # Initialise calibration timestamps.
            calibration_t0 = df_interval.index[0]
            calibration_t1 = df_interval.index[-1]

            # Extract the BGN interval data before the start of the interval.
            if ii == 0:
                df_before = df.loc[df.index < t_discon[0][ii]].copy(deep=True)
                df_before.to_csv(f'validation/processed_data/{dte}_interval00.csv')

            # Extract the BGN interval data after this interval and before the next one.
            if ii + 1 == len(t_discon[1]):
                df_after = df.loc[t_discon[1][ii] < df.index]
            else:
                df_after = df.loc[(t_discon[1][ii] < df.index) & (df.index < t_discon[0][ii+1])]
            df_after.to_csv(f'validation/processed_data/{dte}_interval{ii}{ii+1}.csv')

            # Get the first timestamp of this interval.
            ts: pd.DataFrame = df_interval.iloc[0, :][['hh', 'mm', 'ss']].astype(int)
            lower_datetime = datetime.datetime.strptime(
                f'201510{dte}{ts.loc["hh"]}{ts.loc["mm"]}{ts.loc["ss"]}', '%Y%m%d%H%M%S'
            ).replace(tzinfo=datetime.timezone.utc)
            # Get the final timestamp of this interval.
            ts: pd.DataFrame = df_interval.iloc[-1, :][['hh', 'mm', 'ss']].astype(int)
            upper_datetime = datetime.datetime.strptime(
                f'201510{dte}{ts.loc["hh"]}{ts.loc["mm"]}{ts.loc["ss"]}', '%Y%m%d%H%M%S'
            ).replace(tzinfo=datetime.timezone.utc)

            # ==========================================================================================================
            # MET MAST and TURBINE DATA PROCESSING TO htc, wind AND csv FILES.
            # ==========================================================================================================

            # Determine the mean taw, as a baseline for the wind signals.
            yaw_mean = df_interval.loc[:, 'yaw'].mean()
            # Determine the TI in this interval (in %).
            ws_ti = df_interval.loc[:, 'ws_sonic_345'].std() / df_interval.loc[:, 'ws_sonic_345'].mean() * 100
            # Determine the offset between the wind direction and the turbine yaw.
            df_interval.loc[:, 'woffset_345'] = df_interval.loc[:, 'wdir_sonic_345'] - df_interval.loc[:, 'yaw'].mean()
            # Reset the index of the interval to start from t = 0 s.
            df_interval.index = df_interval.index - df_interval.index[0]
            # Save the full interval data to a csv file.
            df_interval.to_csv(f'validation/processed_data/{dte}_interval{ii}.csv')

            # Start with an empty HTC file
            htc = HTCFile()
            del htc.simulation
            del htc.wind
            del htc.output

            # Add the simulation section.
            htc.add_section(section_name='simulation',
                            members={'time_stop': math.floor(df_interval.index[-1] * 10) / 10,
                                     'solvertype': 1,
                                     'on_no_convergence': 'continue',
                                     }
                            )
            htc.simulation.add_section(section_name='newmark',
                                       members={'deltat': 0.01}
                                       )

            htc.add_section(section_name=base_htc.new_htc_structure.section_name,
                            section=base_htc.new_htc_structure.copy())

            # Add the wind section with data relevant to current interval.
            htc.add_section(section_name='wind',
                            allow_duplicate=True,
                            members={'wsp': 0.,
                                     'density': round(float(df_interval.loc[:, 'density'].mean()), 6),
                                     'tint': 0.,
                                     'horizontal_input': 1,
                                     'center_pos0': [0., 0., -34.5],
                                     'windfield_rotations': [0., 0., 0.],
                                     'shear_format': [1, 1],
                                     'turb_format': 0,
                                     'tower_shadow_method': 1,
                                     },
                            )
            # Add the tower shadow potential section.
            htc.wind.add_section(section_name='tower_shadow_potential',
                                 section=base_htc.wind.tower_shadow_potential.copy()
                                 )
            # Add the line with the met mast wind filename
            htc.wind.add_line('met_mast_wind', [f'./wind/{dte}_interval{ii}.wind',])
            # Add the met_mast_wind block. Also keep this separate to allow putting in the levels.
            wind = htc.wind.add_section(section_name='met_mast_wind',
                                        allow_duplicate=True,
                                        members={'components': 3,
                                                 'nlevels': len(met_mast_sensors),
                                                 'deltat': round(df_interval.index[1] - df_interval.index[0], 6)
                                                 }
                                        )

            # Add the aero section.
            htc.add_section(section_name='aero',
                            section=base_htc.aero.copy())
            # Add the base aeronoise section.
            htc.aero.add_section(section_name='aero_noise',
                                 allow_duplicate=True,
                                 members={'noise_start_end_time': [0, math.floor(df_interval.index[-1] * 10) / 10],
                                          'noise_deltat': 0.05,
                                          'atmospheric_pressure': round(float(df_interval.loc[:, 'pressure'].mean()), 1),
                                          'temperature': round(float(df_interval.loc[:, 'temp_54'].mean()), 1),
                                          'octave_bandwidth': 3,
                                          'bldata_filename': './data/ntk500_bldata_xf.dat_Ncrit3',
                                          'turbulent_inflow_noise': 2,
                                          'turbulent_inflow_thickness_correction': 1,
                                          'inflow_turbulence_intensity': round(float(ws_ti), 1),
                                          'surface_roughness': 1.00,
                                          'trailing_edge_noise': 5,
                                          'stall_noise': 1,
                                          'tip_noise': 0,
                                          'output_filename': f'{dte}_interval{ii}',
                                          }
                                 )

            # Loop over the 8 microphone positions from the NTK measurements.
            for mi, microphone in enumerate(microphones_ENz):
                # Rotate these to match the turbine coordinates (ie rotation by angle = -yaw).
                x = microphone[0] * np.cos(-yaw_mean * np.pi / 180) + microphone[1] * np.sin(-yaw_mean * np.pi / 180)
                y = -microphone[0] * np.sin(-yaw_mean * np.pi / 180) + microphone[1] * np.cos(-yaw_mean * np.pi / 180)
                z = microphone[2]
                # Put these coordinates (rounded to 6 decimals) in the HTC file.
                htc.aero.aero_noise.add_line(name='xyz_observer', values=[round(float(x), 6), round(float(-y), 6), z])

            htc.add_section(section_name='dll', section=base_htc.dll.copy())

            # Create a new output section.
            htc.add_section(section_name='output', )
            # Change the name of the output files.
            htc.output.filename = f'./res/{dte}_interval{ii}'
            htc.output.add_sensor('general', 'time')
            htc.output.add_sensor('aero', 'omega', [])
            htc.output.add_sensor('aero', 'torque', [])
            htc.output.add_sensor('aero', 'power', [])
            htc.output.add_sensor('aero', 'thrust', [])
            htc.output.add_sensor('aero', 'lambda', [])

            # Initialise the numpy array to store the met_mast_wind data for the data file
            met_mast_wind = np.empty((df_interval.shape[0], 3 * len(met_mast_sensors)))
            # Convert the wind offset, and wind tilt to radians.
            w_offs = df_interval.loc[:, 'woffset_345'].to_numpy().flatten() * np.pi / 180
            w_tilt = df_interval.loc[:, 'wtilt_sonic_345'].to_numpy().flatten() * np.pi / 180
            # Loop over the met mast wind sensors.
            for si, (sensor, height) in enumerate(met_mast_sensors.items()):
                # Add the level to the met_mast_wind block.
                wind.add_line('level', [si + 1, height])
                # Add an output sensor to measure the wind at this sensor's height.
                htc.output.add_sensor('wind', 'free_wind', [1, 0, 0, height])

                # Add the u-direction wind.
                met_mast_wind[:, 3 * si + 0] = df_interval.loc[:, sensor].to_numpy().flatten()
                met_mast_wind[:, 3 * si + 0] = met_mast_wind[:, 3 * si + 0] * np.cos(w_offs) * np.cos(w_tilt)
                # Add the v-direction wind.
                met_mast_wind[:, 3 * si + 1] = df_interval.loc[:, sensor].to_numpy().flatten()
                met_mast_wind[:, 3 * si + 1] = met_mast_wind[:, 3 * si + 1] * np.sin(w_offs) * np.cos(w_tilt)
                # Add the w-direction wind.
                met_mast_wind[:, 3 * si + 2] = df_interval.loc[:, sensor].to_numpy().flatten()
                met_mast_wind[:, 3 * si + 2] = met_mast_wind[:, 3 * si + 2] * np.sin(w_tilt)

            # Save the wind to a text-based file.
            np.savetxt(f'ntk500-41/wind/{dte}_interval{ii}.wind', met_mast_wind, fmt='%-.6e')

            # Save the htc file
            htc.simulation.logfile = f'./log/{dte}_interval{ii}_n2.log'
            htc.aero.aero_noise.noise_mode = 2
            htc.save(f'ntk500-41/htc/{dte}_interval{ii}_n2.htc')
            # Set the noise mode to 3 and save the htc file again.
            htc.simulation.logfile = f'./log/{dte}_interval{ii}_n3.log'
            htc.aero.aero_noise.noise_mode = 3
            htc.save(f'ntk500-41/htc/{dte}_interval{ii}_n3.htc')

            # ==========================================================================================================
            # MET MAST, TURBINE and HUMIDITY DATA TO aurlite file.
            # ==========================================================================================================
            humi_start = np.interp(lower_datetime.timestamp(), humidity.index, humidity['humidity'])
            humi_end = np.interp(upper_datetime.timestamp(), humidity.index, humidity['humidity'])

            WinTAurProject('ntk500-41').new_case(case_name=f'{dte}_interval{ii}',
                                                 temp=df_interval['temp_54'].mean(),
                                                 pres=df_interval['pressure'].mean(),
                                                 dens=df_interval['density'].mean(),
                                                 humi=round((humi_start + humi_end) / 2, 2),
                                                 grnd='plywood',
                                                 fs=48000,
                                                 overlap=3,
                                                 )

            # ==========================================================================================================
            # MICROPHONE DATA PROCESSING TO WAV FILES.
            # ==========================================================================================================
            # Load the microphone data files that have data inside the current interval.
            mic_dat = []

            # Create list to store the filenames before the first interval.
            if ii == 0:
                bgn[f'{dte}_interval00'] = []
            # Create list to store filenames between the current and next interval
            after = f'{dte}_interval{ii}{ii+1}'
            bgn[after] = []

            # Loop over all files in the microphone folder.
            for fname in os.listdir(f'validation/NTK_{dte}Oct2015/Mic_data_calib/'):
                if '.tim' in fname and ('20151015' in fname or '20151023' in fname):
                    # If the .tim extension is nin the name, extract the time information from the filename.
                    tme = fname.split('_')[2].replace('.tim', '')
                    # Split up the time information into hours, minutes, seconds.
                    hh, mm, ss = tme[:2], tme[2:4], tme[4:]
                    # Create a datetime object from these three numbers and the date.
                    mic_datetime = datetime.datetime.strptime(
                        f'201510{dte}{hh}{mm}{ss}', '%Y%m%d%H%M%S'
                    ).replace(tzinfo=datetime.timezone.utc)

                    # Check if this file has data inside the current interval.
                    if mic_datetime - lower_datetime > datetime.timedelta(minutes=-2) and upper_datetime > mic_datetime:
                        # If so, actually load the file and add it to the list of data arrays.
                        fpath = os.path.join('validation', f'NTK_{dte}Oct2015', 'Mic_data_calib', fname)
                        mic_dat.append(np.fromfile(fpath, dtype=np.float32).reshape((-1, 8)))

                        # Remove duplicate filenames from the BGN intervals before this interval.
                        for bi in range(ii):
                            if fname in bgn[f'{dte}_interval{bi}{bi+1}']:
                                bgn[f'{dte}_interval{bi}{bi+1}'].remove(fname)

                    # If wav file is not inside the current interval, but before the end time:
                    elif upper_datetime > mic_datetime:
                        # Subtract 2 minutes from the calibration values.
                        calibration_t0 -= 120
                        calibration_t1 -= 120
                        # Add the filename to the list of BGN before the first interval.
                        if ii == 0:
                            bgn[f'{dte}_interval00'].append(fname)

                    else:
                        # Add the filename to interval after this interval.
                        bgn[after].append(fname)
                        # Remove duplicate filenames from the BGN intervals before this interval.
                        for bi in range(ii):
                            if fname in bgn[f'{dte}_interval{bi}{bi+1}']:
                                bgn[f'{dte}_interval{bi}{bi+1}'].remove(fname)

            # Store the calibrations. For some reason, 120 extra seconds are to be subtracted from 23/10/2015.
            time_calibration.loc[(dte, ii), 'start'] = calibration_t0 if dte == 15 else calibration_t0 - 120
            time_calibration.loc[(dte, ii), 'stop'] = calibration_t1 if dte == 15 else calibration_t1 - 120
            # Merge all microphone data from this interval into a pandas DataFrame.
            mic_df = pd.DataFrame(np.concatenate(mic_dat, axis=0),
                                  columns=list(range(1, 9)),
                                  )
            # Assign a time series to it.
            mic_df.index = np.linspace(0, mic_df.shape[0] / mic_fs[dte], mic_df.shape[0])

            # Loop over the microphones.
            for mic in range(1, 9):
                # Extract the signal and convert to 32-bit floats.
                sig = mic_df.loc[:, mic].to_numpy().astype(np.float32)
                # Save the signal to a wav file.
                spio.wavfile.write(f'validation/processed_data/rec_wav/{dte}_interval{ii}_mic{mic}.wav', mic_fs[dte], sig)

                # Load the wav file and check if it matches the original data.
                _, sig_in = spio.wavfile.read(f'validation/processed_data/rec_wav/{dte}_interval{ii}_mic{mic}.wav')
                print(f'\t - Mic. {mic}: WAV equal to data = {np.all(np.isclose(sig, sig_in))}')

    # Store the background noise filenames, per interval, to a dat file.
    lines = []
    for interval, fnames in bgn.items():
        line = f'{interval}:'
        for fname in fnames:
            line += f'{fname},'
        line += '\n'
        lines.append(line)

    with open('validation/processed_data/bgn_intervals.dat', 'w') as f:
        f.writelines(lines)

    # Store the time calibration.
    time_calibration.to_csv('validation/processed_data/time_calibration.csv')

    # ==================================================================================================================
    # Conversion of BGN data to wav files.
    # ==================================================================================================================
    for line in lines:
        interval, tim_files = line.split(':')
        tim_files = tim_files.split(',')[:-1]

        if not tim_files:
            continue

        dte = int(interval[:2])
        fs = mic_fs[dte]

        mic_df = []

        for file in tim_files:
            dat = np.fromfile(f'validation/NTK_{dte}Oct2015/Mic_data_calib/{file}', dtype=np.float32).reshape(
                (-1, 8))
            mic_df.append(dat)

        mic_df = pd.DataFrame(np.concatenate(mic_df), columns=range(1, 9))

        for mic in range(1, 9):
            wavfile = WavFile(f'validation/processed_data/bgn_wav/{interval}_mic{mic}.wav',
                              wav=mic_df.loc[:, mic].to_numpy().flatten(),
                              fs=fs)

            wavfile.write()

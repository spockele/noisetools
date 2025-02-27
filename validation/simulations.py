"""Simulation code for the validation of WinTAur Lite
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

from noisetools.sound_levels import ospl_t
from noisetools.wavfile import WavFile
from noisetools.pysqat import PySQAT
from wintaur_lite import WinTAurCase
from wetb.hawc2 import HTCFile
import pandas as pd
import numpy as np
import shutil
import time
import os


# Get the location of APPDATA
appdata = os.getenv('APPDATA')
# HAWC2 should be in APPDATA, so get the path there.
h2_path = os.path.join(appdata, 'HAWC2 32-bit', 'HAWC2MB.exe')


def run_validation_simulation(dte: int,
                              interval: int
                              ) -> None:
    """
    Code to run the validation simulations.

    Parameters
    ----------
    dte: int
        Date number for the interval to simulate (15 or 23).
    interval: int
        Interval number for the interval to simulate.
    """
    # Run the TURBINE simulations (ie noise_mode = 2).
    t0 = time.time()
    htc = HTCFile(filename=f'ntk500-41/htc/{dte}_interval{interval}_n2.htc')
    try:
        htc.simulate(h2_path)
    except Exception as e:
        print('Encountered expected exception:')
        print(e)

    # Run the NOISE simulations (ie noise_mode = 3).
    t1 = time.time()
    htc = HTCFile(filename=f'ntk500-41/htc/{dte}_interval{interval}_n3.htc')
    try:
        htc.simulate(h2_path)
    except Exception as e:
        print('Encountered expected exception:')
        print(e)
    # Save the final time.
    t2 = time.time()

    # Run the WinTAur lite part of the simulation
    case = WinTAurCase('ntk500-41', f'{dte}_interval{interval}')
    case.run()
    # Save the final time.
    t3 = time.time()

    # Create the timing folder if it doesn't exist yet.
    if not os.path.isdir('ntk500-41/timing/'):
        os.mkdir('ntk500-41/timing/')

    # Save the simulation timing to a very simple text file.
    with open(f'ntk500-41/timing/{dte}_interval{interval}.txt', 'w') as f:
        f.writelines([f'{t0},{t1},{t2},{t3}\n', f'{t3 - t0},{t1 - t0},{t2 - t1},{t3 - t2}'])

    # Copy the simulation outputs to the validation folder
    if not os.path.isdir('validation/processed_data/sim_wav'):
        os.mkdir('validation/processed_data/sim_wav')

    for fname in os.listdir('ntk500-41/wav'):
        if f'{dte}_interval{interval}' in fname and fname.endswith('.wav'):
            shutil.copy(f'ntk500-41/wav/{fname}', f'validation/processed_data/sim_wav/{fname}')


def run_sqat(dte: int,
             interval: int
             ) -> None:
    """
    Run the SQAT analysis of the validation simulations.

    Parameters
    ----------
    dte: int
        Date number for the interval to simulate (15 or 23).
    interval: int
        Interval number for the interval to simulate.
    """
    # Start the MATLAB engine.
    pysqat = PySQAT()

    # Set the chunk and overlap length in seconds.
    t_sqat = 30
    t_overlap = 3

    for rec_wav in ('rec', 'wav'):
        # Loop over the microphone numbers
        for mic in range(1, 8 + 1):
            # Set the filename for the wav file.
            wav_fname = f'{dte}_interval{interval}_mic{mic}.wav'

            # Depending on the selection, set the path to the wav file and output csv file.
            wav_fpath = os.path.abspath(f'validation/processed_data/{rec_wav}_wav/{wav_fname}')
            csv_fpath = os.path.abspath(f'validation/processed_data/{rec_wav}_sqat/'
                                        f'{wav_fname.replace(".wav", ".csv")}')

            # Print to give feedback.
            print(rec_wav, wav_fname)

            # Set the filepath for the chunks' temporary wav file.
            temp_fpath = wav_fpath.replace('.wav', '_temp.wav')
            # Create a list to collect chunk outputs.
            sqm_collect: list[pd.DataFrame] = []
            loudness_collect: list[pd.DataFrame] = []
            specific_loudness_collect: list[pd.DataFrame] = []
            # Obtain the interval wav file.
            wav = WavFile(wav_fpath)
            print(wav.fs)
            wav.resample(48000)

            # Loop over the chunks (by checking if a new chunk would pass the wav file length).
            si = 0
            while si * t_sqat + t_overlap < wav.duration:
                print(si)
                # Set the start and end indices for the chunk.
                ts, tf = si * t_sqat, min((si + 1) * t_sqat + t_overlap, wav.duration)
                # Write the chunk to a temporary wav file.
                wav.export(ts, tf, temp_fpath, write=True)

                # Run SQAT (Zwicker [1]_ model for Psychoacoustic Annoyance).
                sqat_out = pysqat.psychoacoustic_annoyance_zwicker1999(temp_fpath)
                # Extract the instantaneous SQM signals from the results
                sqat_df = pysqat.extract_instantaneous_sqms(sqat_out)
                # Remove first second (remove transients) and ensure the last 2 seconds are cut (due to windowing).
                sqat_df = sqat_df.loc[(1 < sqat_df.index.to_numpy()) &
                                      (sqat_df.index.to_numpy() <= t_sqat + (t_overlap - 2)), :]

                loudness_df, specific_loudness_df = pysqat.extract_instantaneous_loudness(sqat_out['L'])

                # Adjust the chunk time series.
                if si:
                    sqat_df.index = sqat_df.index + sqm_collect[-1].index[-1] - (t_overlap - 2)
                    loudness_df.index = loudness_df.index + loudness_collect[-1].index[-1] - (t_overlap - 2)
                    specific_loudness_df.index = specific_loudness_df.index + (specific_loudness_collect[-1].index[-1] -
                                                                               (t_overlap - 2))

                # Add the final DataFrame to the list.
                sqm_collect.append(sqat_df)
                loudness_collect.append(loudness_df)
                specific_loudness_collect.append(specific_loudness_df)
                # Increase loop index.
                si += 1

            # Remove the temporary file.
            os.remove(temp_fpath)
            # Concatenate all the chunks' DataFrames.
            sqm_out = pd.concat(sqm_collect, axis='index')
            # Write the final DataFrame to a csv file for further processing.
            sqm_out.to_csv(csv_fpath)

            # Concatenate all the chunks' DataFrames.
            loudness_out = pd.concat(loudness_collect, axis='index')
            # Write the final DataFrame to a csv file for further processing.
            loudness_out.to_csv(csv_fpath.replace('.csv', '_loudness.csv'))
            # Concatenate all the chunks' DataFrames.
            specific_loudness_out = pd.concat(specific_loudness_collect, axis='index')
            # Write the final DataFrame to a csv file for further processing.
            specific_loudness_out.to_csv(csv_fpath.replace('.csv', '_specific_loudness.csv'))

    # Stop MATLAB in its tracks.
    pysqat.stop_sqat()


def run_ospl(dte: int,
             interval: int
             ) -> None:
    """
    Calculate OSPL(t) of each interval.

    Parameters
    ----------
    dte: int
        Date number for the interval to simulate (15 or 23).
    interval: int
        Interval number for the interval to simulate.
    """


    # Loop over the microphone numbers
    for mic in range(1, 8 + 1):
        print(mic)
        # Set the filename for the wav file.
        wav_fname = f'{dte}_interval{interval}_mic{mic}.wav'

        for sim_rec in ('sim', 'rec'):
            wav_fpath = os.path.abspath(f'validation/processed_data/{sim_rec}_wav/{wav_fname}')
            wav = WavFile(wav_fpath)

            dt_ospl = 0.02

            df = pd.DataFrame(index=np.arange(0, wav.duration, dt_ospl), columns=['na', 'A', 'C'])
            df.loc[:, 'na'] = ospl_t(wav.wav_left, wav.fs, delta_t=dt_ospl)[1]
            df.loc[:, 'A'] = ospl_t(wav.wav_left, wav.fs, delta_t=dt_ospl, weighting='A')[1]
            df.loc[:, 'C'] = ospl_t(wav.wav_left, wav.fs, delta_t=dt_ospl, weighting='C')[1]
            df.to_csv(f'validation/processed_data/{sim_rec}_ospl/{wav_fname.replace(".wav", ".csv")}')

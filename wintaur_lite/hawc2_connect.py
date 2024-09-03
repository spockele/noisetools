"""Module with all function to connect to HAWC2.
"""
from wetb import hawc2
import pandas as pd
import numpy as np
import os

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


HAWC2_PATH = os.path.join(os.getenv('APPDATA'), 'HAWC2 32-bit', 'HAWC2MB.exe')


def read_hawc2_noise_psd(model_path: str | os.PathLike, output_filename: str, obs: int,
                         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Read the HAWC2 aero_noise module PSD output file for a specific simulation.

    Parameters
    ----------
    model_path: str | os.PathLike
        Path to the HAWC2 model.
    output_filename: str
        The output_filename set in the aero.aero_noise section of the HAWC2 input file.
    obs: int
        Observer number to load the output from.

    Returns
    -------
    Two DataFrames with all the data from the HAWC2 output file.
    0: Noise, 1: Header data over time.
    """
    # Define the full file path
    fpath = os.path.join(model_path, 'res', f'{output_filename}_noise_psd_Obs{str(obs).zfill(3)}.out')
    # Define the header length explicitly and define the noise models.
    header_length = 6
    noise_models = ['All', 'TI', 'TE', 'ST', 'TP', ]
    # Open the file and read the lines.
    with open(fpath, 'r') as f:
        lines = f.readlines()

    # Read which noise mode is used.
    noise_mode = int(lines[0].strip('\n')[-1])
    # Define the blade numbers for the DataFrame columns based on the noise output mode.
    if noise_mode == 3:
        n_blades = 3
        blades = ['All', 'Blade 1', 'Blade 2', 'Blade 3', ]
    elif noise_mode == 4:
        n_blades = int(lines[1].strip('\n')[19:21])
        blades = ['All'] + [f'Blade {n + 1}' for n in range(n_blades)]
    # Only modes 3 and 4 are supported explicitly, not sure about mode 1...
    else:
        raise NotImplementedError('Output files of noise_mode other than 3 and 4 '
                                  'are not supported by this function.')
    # Read the header from the file.
    header = lines[:header_length]
    # Check the number of frequencies.
    nfreq = int(header[4][-4:])
    # Define the number of rows per time step.
    rows_per_t = nfreq + 2

    # Read the timestamp headers separately.
    t_lines = lines[header_length::rows_per_t]
    # Define the column numbers with the per blade azimuth angles (necessary to support noise_mode=4).
    cols = [21 + i for i in range(n_blades)]
    # Create a dataframe from the header lines. Select the correct data columns directly.
    df_header = pd.DataFrame([line.split() for line in t_lines]).loc[:, [1, 5, 6, 7, 11, ] + cols].astype(np.float64)
    # Define the column names.
    df_header.columns = ['t (s)', 'hub x (m)', 'hub y (m)', 'hub z (m)', 'v (m/s)',
                         ] + [f'azim {i} (deg)' for i in range(n_blades)]
    # Change the index to the time column.
    df_header: pd.DataFrame = df_header.set_index('t (s)')
    # Extract the timestamps to use in the multi-index of the noise DataFrame.
    dft = np.repeat(df_header.index, nfreq)

    def skiprows_func(row_idx: int) -> bool:
        """
        !! INTERNAL FUNCTION OF read_hawc2_noise_psd() !!
        Function for pd.read_csv to determine which rows of the HAWC2 aero_noise output file to skip.

        Parameters
        ----------
        row_idx: int
            Index of the row to determine a skip

        Returns
        -------
        Boolean indicating if row is to be skipped.
        """
        data_idx = row_idx - header_length
        block_idx = data_idx // rows_per_t
        f_idx = data_idx - block_idx * rows_per_t

        return row_idx < header_length or f_idx < 1

    # Read the noise data separately from the file.
    df: pd.DataFrame = pd.read_csv(fpath, header=None, index_col=None, delimiter='\s+',
                                   skiprows=lambda x: skiprows_func(x), )
    # Create a multi-index to support the 3D nature of the spectrogram output.
    df.index = pd.MultiIndex.from_arrays([dft, df.loc[:, 0], ], names=['t (s)', 'f (Hz)'])
    # Exclude the first column, as it is now one of the indexes.
    df = df.loc[:, 1:]
    # Define the columns through a product multi-index of the blades and noise models.
    df.columns = pd.MultiIndex.from_product([blades, noise_models], names=['Blade', 'Noise Model'])

    return df, df_header


def run_hawc2_simulation(model_path: str | os.PathLike, htc_filename: str | os.PathLike,
                         simulation_params: list[dict], wind_params: list[dict], output_params: list[dict],
                         aero_noise_params: list[dict], xyz_observers: list[list[int | float | np.number]]):

    model_path = os.path.abspath(model_path)
    htc_path = os.path.join(model_path, htc_filename)

    htc = hawc2.HTCFile(filename=htc_path, modelpath=model_path)

    [htc.simulation.add_line(line['name'], line['values'], comments=line['comments'])
     for line in simulation_params]
    [htc.wind.add_line(line['name'], line['values'], comments=line['comments'])
     for line in wind_params]

    if 'aero_noise' not in htc.aero.keys():
        htc.aero.add_section('aero_noise')
    [htc.aero.aero_noise.add_line(line['name'], line['values'], comments=line['comments'])
     for line in aero_noise_params]
    [htc.aero.aero_noise.add_line('xyz_observer', observer, comments='')
     for observer in xyz_observers]

    if 'output' not in htc.keys():
        htc.add_section('output')
    [htc.output.add_sensor(line['type'], line['name'], line['args'], comment=line['comments'])
     for line in output_params]

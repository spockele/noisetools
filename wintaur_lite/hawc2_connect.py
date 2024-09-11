"""Module with all function to connect to HAWC2.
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

from wetb import hawc2
import pandas as pd
import numpy as np
import os


__all__ = ['read_hawc2_noise_psd', 'simulate_hawc2_noise', ]


HAWC2_PATH = os.path.join(os.getenv('APPDATA'), 'HAWC2 32-bit', 'HAWC2MB.exe')


def read_hawc2_noise_psd(model_path: str | os.PathLike,
                         output_filename: str, obs: int,
                         start_at: str = 'zero'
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
    start_at: str, optional (default='zero')
        Indicate what the start time of the time signal should be:
            - 'zero': start the time at t=0 s
            - 'hawc2': start the time at the first HAWC2 noise timestep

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
    df_header = pd.DataFrame([line.split() for line in t_lines])
    df_header = df_header.loc[:, [1, 5, 6, 7, 11, ] + cols + [cols[-1] + 4]].astype(np.float64)
    # Define the column names.
    df_header.columns = ['t (s)', 'hub x (m)', 'hub y (m)', 'hub z (m)', 'v (m/s)',
                         ] + [f'azim {i} (deg)' for i in range(n_blades)] + ['r (m)']
    # Change the index to the time column.
    df_header: pd.DataFrame = df_header.set_index('t (s)')
    if start_at.lower() == 'zero':
        df_header.index = df_header.index - df_header.index[0]
    elif not start_at.lower() == 'hawc2':
        raise ValueError(f"Invalid entry for 'start_at'. Got {start_at}, but expected 'zero' or 'hawc2'.")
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


def extract_hawc2_noise(h2_noise: pd.DataFrame,
                        blade: str = 'All',
                        model: str = 'All'
                        ) -> pd.DataFrame:
    """
    Extract the noise data from a specific blade and noise model from a HAWC2 output file.

    Parameters
    ----------
    h2_noise: pandas.DataFrame
        Pandas DataFrame, as obtained with read_hawc2_noise_psd.
    blade: str, optional (default='All')
        String indicator of the blade for which to extract the noise data.
            - 'All': noise output for the whole turbine.
            - 'Blade <x>': noise output for blade number <x>. For noise generated in mode 3: <x> in [1, 2, 3],
                noise generated in noise mode 4: <x> in [1, ... , n_azim].
    model: str, optional (default='All')
        String indicator of the noise model for which to extract the noise data.
            - 'All': the combined result with all models.
            - 'TE': turbulent boundary layer trailing-edge noise.
            - 'TI': Turbulent inflow noise.
            - 'ST': Stall noise.
            - 'TP': Tip noise. (not implemented in HAWC2 version <= 13.1.0)

    Returns
    -------
    A pandas DataFrame with the spectrogram of the selected noise model, and wind turbine blade.
    Index (axis=0) is the frequency axis, Columns (axis=1) is the time axis.

    """
    # Get the selected data from the DataFrame.
    extract: pd.Series = h2_noise[blade][model]
    # Reshape from the MultiIndexed Series (N_f * N_t, 1) to a simply indexed DataFrame (N_f, N_t).
    extract: pd.DataFrame = extract.reset_index().pivot(index='f (Hz)', columns='t (s)', values=model)

    return extract


def simulate_hawc2_noise(model_path: str | os.PathLike, htc_filename: str | os.PathLike, case_name: str,
                         simulation_params: list[dict[str: str, str: list, str: str]],
                         wind_params: list[dict[str: str, str: list, str: str]],
                         output_params: list[dict[str: str, str: list, str: str]],
                         aero_noise_params: list[dict[str: str, str: list, str: str]],
                         xyz_observers: list[list[int | float | np.number]],
                         noise_mode: int = 3, reset_noise_store: bool = False,
                         ) -> tuple[str, str, str]:
    """
    Function to run HAWC2 noise simulations. The htc file and parameters in the 4 '_params' dictionaries should be such
    that they define all required parameters for a HAWC2 simulation.

    Parameters
    ----------
    model_path: str | os.PathLike
        Path to the HAWC2 model.
    htc_filename: str | os.PathLike
        Name of the base HTC file for the HAWC2 simulation. This is relative to 'model_path'.
    case_name: str
        String giving a name to this specific simulation run. Will be used for the output files.
    simulation_params: list[dict[str: str, str: list, str: str]]
        List of structured dictionaries to pass parameters to the 'simulation' block of the htc file.
        The entries in each dictionary are passed to HTCFile.add_line(), therefore, each dictionary should be
        structured as follows: ``{'name': <str>, 'values': <list>, 'comments': <str>}``
    wind_params: list[dict[str: str, str: list, str: str]]
        List of structured dictionaries to pass parameters to the 'wind' block of the htc file.
        The entries in each dictionary are passed to HTCFile.add_line(), therefore, each dictionary should be
        structured as follows: ``{'name': <str>, 'values': <list>, 'comments': <str>}``
    output_params: list[dict[str: str, str: list, str: str]]
        List of structured dictionaries to pass parameters to the 'output' block of the htc file.
        The entries in each dictionary are passed to HTCFile.add_line(), therefore, each dictionary should be
        structured as follows: ``{'type': <str>, 'name': <str>, 'values': <list>, 'comments': <str>}``
    aero_noise_params: list[dict[str: str, str: list, str: str]]
        List of structured dictionaries to pass parameters to the 'aero.aero_noise' block of the htc file.
        The entries in each dictionary are passed to HTCFile.add_line(), therefore, each dictionary should be
        structured as follows: ``{'name': <str>, 'values': <list>, 'comments': <str>}``
    xyz_observers: list[list[int | float | np.number]]
        List of observer positions to pass to the 'aero.aero_noise' block of the htc file. HAWC2 will output the noise
        results for these observer positions under their index in the list plus one. (i.e. observer at index 1 will be
        output under 'Obs002'. Each entry should be a list with 3 floats, representing the x,y,z coordinates of the
        observers in the HAWC2 global coordinate system.
    noise_mode: int, optional (default=3)
        Noise mode for the final calculation of noise, after generating the HAWC2 aero noise store file.
        This should be either ``3`` or ``4``. Defaults to 3.
    reset_noise_store: bool, optional (default=False)
        Boolean to indicate if the noise store file for this 'case_name' should be calculated again by HAWC2. By
        default, if the noise store already exists, it will not be calculated again. This should be set to True when
        running the same 'case_name' with different simulation conditions.

    Returns
    -------
    File paths for the:
        - Newly generated HTC file for this simulation case
        - Log file for this simulation case
        - Directory and file name for the HAWC2 base output files. (without the file extensions)

    """
    # Set the paths of the HAWC2 model and htc file.
    model_path = os.path.abspath(model_path)
    htc_path = os.path.join(model_path, htc_filename)
    # Load the htc file.
    htc = hawc2.HTCFile(filename=htc_path, modelpath=model_path)

    # Add the simulation parameters to the htc file.
    log_file = f'./log/{case_name}.log'
    htc.simulation.logile = log_file
    [htc.simulation.add_line(line['name'], line['values'], comments=line['comments'])
     for line in simulation_params]
    # Add the wind parameters to the htc file.
    [htc.wind.add_line(line['name'], line['values'], comments=line['comments'])
     for line in wind_params]

    # Make sure the aero.aero_noise section is there.
    if 'aero_noise' not in htc.aero.keys():
        htc.aero.add_section('aero_noise')
    htc.aero.aero_noise.output_filename = f'{case_name}'
    # Add the aero noise parameters to the htc file.
    [htc.aero.aero_noise.add_line(line['name'], line['values'], comments=line['comments'])
     for line in aero_noise_params]
    # Add the observer locations to the aero noise section.
    [htc.aero.aero_noise.add_line('xyz_observer', observer, comments='')
     for observer in xyz_observers]

    # Add the output section, in case it is not present.
    if 'output' not in htc.keys():
        htc.add_section('output')
    res_file = f'./res/{case_name}'
    htc.output.filename = res_file
    # Add output sensors to the htc file.
    [htc.output.add_sensor(line['type'], line['name'], line['args'], comment=line['comments'])
     for line in output_params]

    # Save the new HTC file to avoid
    htc_outpath = os.path.join(model_path, 'htc', f'{case_name}.htc')
    htc.save(htc_outpath)

    # Make sure there is a '.\res' directory in the HAWC2 model folder.
    if not os.path.exists(os.path.join(model_path, 'res')):
        os.mkdir(os.path.join(model_path, 'res'))

    # Run the HAWC2 simulation with noise mode 2, only when it is required.
    if not os.path.exists(os.path.join(model_path, 'res', f'{case_name}_noise_store.dat')) or reset_noise_store:
        htc.aero.aero_noise.noise_mode = 2
        try:
            htc.simulate(HAWC2_PATH)
        except Exception as e:
            print(f'Caught exception when running HAWC2 noise simulation: {e}.')

    # Run the HAWC2 noise simulation with the desired noise mode.
    htc.aero.aero_noise.noise_mode = noise_mode
    try:
        htc.simulate(HAWC2_PATH)
    except Exception as e:
        print(f'Caught exception when running HAWC2 noise simulation: {e}.')

    # Output the file paths of all files relevant to this case
    return htc_outpath, os.path.join(model_path, log_file), os.path.join(model_path, res_file),

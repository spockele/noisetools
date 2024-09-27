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


__all__ = ['simulate_hawc2_noise', 'fname_hawc2_noise_psd']


HAWC2_PATH = os.path.join(os.getenv('APPDATA'), 'HAWC2 32-bit', 'HAWC2MB.exe')


def fname_hawc2_noise_psd(model_path: str | os.PathLike,
                          output_filename: str,
                          obs: int,) -> str:
    """
    Return the file name of a HAWC2 noise PSD file, given the inputs for a HAWC2 noise simulation.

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
    String with the full path to an output file.

    """
    return os.path.join(model_path, 'res', f'{output_filename}_noise_psd_Obs{str(obs).zfill(3)}.out')


def simulate_hawc2_noise(model_path: str | os.PathLike,
                         htc_filename: str | os.PathLike,
                         case_name: str,
                         simulation_params: list[dict[str: str, str: list, str: str]],
                         wind_params: list[dict[str: str, str: list, str: str]],
                         output_params: list[dict[str: str, str: list, str: str]],
                         aero_noise_params: list[dict[str: str, str: list, str: str]],
                         xyz_observers: list[list[int | float | np.number]],
                         noise_mode: int = 3,
                         reset_noise_store: bool = False,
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
    htc.aero.aero_noise.output_filename = case_name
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
    return htc_outpath, os.path.join(model_path, log_file), os.path.join(model_path, res_file)

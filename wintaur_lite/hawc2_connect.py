"""Module with all function to connect to HAWC2.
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

from wetb import hawc2
import os


__all__ = ['simulate_hawc2_noise', ]

HAWC2_PATH = os.path.join(os.getenv('APPDATA'), 'HAWC2 32-bit', 'HAWC2MB.exe')


def simulate_hawc2_noise(model_path: str | os.PathLike,
                         htc_filename: str | os.PathLike,
                         case_name: str,
                         noise_mode: int = 3,
                         reset_noise_store: bool = False,
                         ) -> tuple[str, str, str]:
    """
    Function to run HAWC2 noise simulations. The htc file should define all required parameters for a HAWC2 simulation.

    Parameters
    ----------
    model_path: str | os.PathLike
        Path to the HAWC2 model.
    htc_filename: str | os.PathLike
        Name of the base HTC file for the HAWC2 simulation. This is relative to 'model_path'.
    case_name: str
        String giving a name to this specific simulation run.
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
    htc_path = os.path.join(model_path, htc_filename)
    # Load the htc file.
    htc = hawc2.HTCFile(filename=htc_path, modelpath=model_path)

    # Make sure there is a '.\res' directory in the HAWC2 model folder.
    if not os.path.exists(os.path.join(model_path, 'res')):
        os.mkdir(os.path.join(model_path, 'res'))

    # Run the HAWC2 simulation with noise mode 2, only when it is required.
    if not os.path.exists(os.path.join(model_path, 'res', f'{case_name}_noise_store.dat')) or reset_noise_store:
        htc.aero.aero_noise.noise_mode = 2
        try:
            print(f'\tRunning HAWC2 aeroelastic simulation...')
            htc.simulate(HAWC2_PATH)
        except Exception as e:
            print(f'\tCaught exception when running HAWC2 noise simulation:\n{e}\nContinuing...\n')

    # Run the HAWC2 noise simulation with the desired noise mode.
    htc.aero.aero_noise.noise_mode = noise_mode
    try:
        print(f'\tRunning HAWC2 aeroacoustic post-processing...')
        htc.simulate(HAWC2_PATH)
    except Exception as e:
        print(f'\tCaught exception when running HAWC2 noise simulation:\n{e}\nContinuing...\n')

    log_file: str = htc.simulation.logfile.values[0]
    res_file: str = htc.output.filename.values[0]

    # Output the file paths of all files relevant to this case
    return htc.filename, os.path.join(model_path, log_file), os.path.join(model_path, res_file)

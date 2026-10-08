""" Functions for interaction with WinTAur Lite
"""
# Copyright 2026 Josephine Pockelé
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from configobj import ConfigObj, flatten_errors, get_extra_values
from configobj.validate import Validator, VdtMissingValue
from typing import Literal
import pandas as pd
import numpy as np
import warnings
import shutil
import os

from . import hawc2 as h2

# Define the WinTAurCase configspec.
configspec_path = os.path.join(os.path.dirname(__file__), 'wintaur.aurlite')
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
        else:
            # Read existing. (will start new one when it does not exist yet).
            super().__init__(self.case_path, configspec=configspec)
            self.validate_case()

    def __repr__(self) -> str:
        return f"<WinTAurCase: '{self.case_name}' in project '{self.project_path}'>"

    def validate_case(self,
                      ) -> None:
        """
        Function to do the validation of a new WinTAur case.
        """
        # Run the validation of the case file.
        validation = self.validate(validator, preserve_errors=True)

        self['hawc2_noise']['fname'] = self['hawc2_noise']['fname'] if self['hawc2_noise']['fname'] else self.case_name

        # Check for HAWC2 output files.
        if (not os.path.exists(h2.noise_fname(self.project_path, self['hawc2_noise']['fname'], 1))
                and not self['hawc2_noise']['run']):
            raise FileNotFoundError(f"{self.case_name}, Section hawc2_noise, entry 'run': "
                                    f"No HAWC2 noise output found for this case. Set hawc2_noise.run to True.")

        # Go over the errors in the validation.
        for section, key, error in flatten_errors(self, validation):
            # If there is an actual Exception, change the message and raise it.
            if issubclass(type(error), Exception):
                msg = error.args[0]
                msg = f"{self.case_name}, Section {section}, entry '{key}': " + msg
                error.args = (msg,)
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
        if not self['observers']:
            raise VdtMissingValue(f"{self.case_path}: Section ['observers']: no observers defined.")

        # Only after that, warn the user of extra entries in the case file.
        for warn_msg in extra_warn:
            warnings.warn(warn_msg, category=UserWarning, stacklevel=2)

    param_variations = {'turb': ['1', 'weak', 'medium', 'strong'],
                        'grnd': ['snow', 'forest', 'grass', 'dirt_roadside', 'dirt', 'asphalt', 'concrete', 'perfect', 'absorb'],
                        'mode': ['point', 'distribute', 'constant'],
                        'mech': ['Total', 'TI', 'TE', 'ST', ]
                        }

    def generate_matrix(self,
                        labels: list[str],
                        turb: Literal['weak', 'medium', 'strong', 'All'] | Literal[0, 1] | list[Literal['weak', 'medium', 'strong', 'All'] | Literal[0, 1]] = 1,
                        grnd: Literal['snow', 'forest', 'grass', 'dirt_roadside', 'dirt', 'asphalt', 'concrete', 'perfect', 'absorb','All'] | list[Literal['snow', 'forest', 'grass', 'dirt_roadside', 'dirt', 'asphalt', 'concrete', 'perfect', 'absorb', 'All']] = 'grass',
                        mode: Literal['point', 'distribute', 'constant', 'All'] | list[Literal['point', 'distribute', 'constant', 'All']] = 'distribute',
                        observers: list[int] | list[list[int]] | None = None,
                        mech: Literal['Total', 'TI', 'TE', 'ST', 'TP', 'All'] | list[Literal['Total', 'TI', 'TE', 'ST', 'TP', 'All']] = 'Total',
                        ):
        """

        Parameters
        ----------
        labels
        turb
        grnd
        mode
        observers
        mech

        Returns
        -------

        """
        self['mode'] = 'matrix'
        self.write()

        observers = np.array(observers, dtype=str)
        if observers.ndim == 2:
            observers = [';'.join(obs_list) for obs_list in observers]
        elif observers.ndim == 1:
            observers = len(labels) * [';'.join(observers)]

        params = {'turb': turb, 'grnd': grnd, 'mode': mode, 'observers': observers, 'mech': mech, }

        try:
            matrix = pd.DataFrame(params, index=labels)

        except ValueError:
            for pname, param in params.items():
                if isinstance(param, list):
                    if pname != 'observers' and len(param) != len(labels):
                        raise ValueError(f'Length of parameter list {pname} does not match length of label list.')

        for label in labels:
            _, counts = np.unique(matrix.loc[label, ['turb', 'grnd', 'mode', 'mech']], return_counts=True)
            if np.any(counts > 1):
                raise ValueError(f'The case with label {label}, contains two parameters set to all. This is currently unsupported!'
                                 )

        matrix.to_csv(f'{self.project_path}/{self.case_name}_matrix.csv')
        return matrix

    def load_matrix(self) -> tuple[list, dict[str, list], dict[str, pd.DataFrame]]:
        """

        Returns
        -------

        """
        matrix = pd.read_csv(f'{self.project_path}/{self.case_name}_matrix.csv',
                             index_col=0
                             )

        observers = {}
        variations = {}

        for label in matrix.index:
            observers[label] = [obs for obs in str(matrix.loc[label, 'observers']).split(';')]
            matrix.drop('observers', axis='columns')

            col_all = matrix.columns.values[matrix.loc[label].values == 'All']

            if col_all:
                param_variations = self.param_variations[col_all.item()]

                row_repeat = np.tile(matrix.loc[label].values, (len(param_variations), 1))
                row_repeat = pd.DataFrame(row_repeat, index=param_variations, columns=matrix.columns)

                row_repeat.loc[:, col_all.item()] = param_variations
                variations[label] = row_repeat
            else:
                variations[label] = pd.DataFrame(matrix.loc[[label]])

        return list(matrix.index.values), observers, variations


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

            self.case_names = []
            self.cases = []

        elif not os.path.exists(self.project_path):
            raise FileNotFoundError(f'Project path {self.project_path} does not exist.')

        else:
            self.case_names = [case.replace('.aurlite', '') for case in os.listdir(self.project_path)
                               if case.endswith('.aurlite')]
            self.cases = [WinTAurCase(self.project_path, case) for case in self.case_names]

        required_dirs = ['htc', 'log', 'res', 'turb', ]
        for required_dir in required_dirs:
            if not os.path.isdir(os.path.join(self.project_path, required_dir)):
                os.mkdir(os.path.join(self.project_path, required_dir))

    def new_case(self,
                 case_name: str,
                 rotor_diameter: float,
                 hub_diameter: float,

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

                 observers: tuple[tuple[str, float, float, float]] | None = None,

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

        [observers] parameters

        observers: tuple[tuple[str | float]], optional (default = None)
            List of observation points in the HAWC2 global coordinate system.
            Each point is a list containing: [name string, x, y, z].
            Required parameter when ``[hawc2_noise] run=True``.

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

        # Add the HAWC2 parameters, if hawc2_noise.run = True.
        if run:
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

        # Add the observer locations if they are defined.
        if observers is not None:
            new_case['observers'] = {}
            for obs, observer in enumerate(observers):
                new_case['observers'][str(obs)] = {}
                new_case['observers'][str(obs)]['name'] = observer[0]
                new_case['observers'][str(obs)]['pos'] = observer[1:4]

        # Add the reconstruction parameters.
        new_case['reconstruction'] = {}
        new_case['reconstruction']['seed'] = seed
        new_case['reconstruction']['mech'] = mech
        new_case['reconstruction']['fs'] = fs
        new_case['reconstruction']['overlap'] = overlap

        # Validate the case file. This will throw errors for invalid entries.
        new_case.validate_case()
        # Write the case file to disk.
        new_case.write()

        # Add the case to the project level lists.
        self.case_names.append(case_name)
        self.cases.append(new_case)

        return new_case

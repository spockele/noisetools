# Python Noise Toolbox (Noisetools)
A Python noise analysis and research toolbox developed for my PhD.

![GitHub Release](https://img.shields.io/github/v/release/spockele/noisetools?logo=github) ![GitHub License](https://img.shields.io/github/license/spockele/noisetools)

---

### Developed by
[**_Josephine Pockelé_**](https://orcid.org/0009-0002-5152-9986)\
PhD Candidate, [TU Delft, faculty of Aerospace Engineering](https://www.tudelft.nl/lr/).\
Email: [j.s.pockele@tudelft.nl](mailto:j.s.pockele@tudelft.nl)\
LinkedIn: [Josephine Pockelé](https://www.linkedin.com/in/josephine-pockele)

## Noisetools Package

The primary component of this repository is the *noisetools* package. Wheels and tarballs of this package are included in the GitHub releases.

- ***demo_array.py***

    Module to work with the TDMS data from the custom array of the TU Delft Aerospace Engineering, Operations and Environment section.
    
    The file **array_calibration.csv** contains a per-microphone calibration dataset in both dB and Pa/Pa.


- ***hawc2.py***

    Module with functions to interact with [HAWC2](http://www.hawc2.dk/).


- ***octave_band.py***

    Module containing a class to handle operations with octave band sound/attenuation/amplification spectra.
    It is recommended to only use 1/1, 1/3, 1/6 and 1/12.
    
    This module is designed to comply with IEC 61260-1:2014 [[1](#iec61260)]


- ***sound_levels.py***
    
    Module with functions to determine equivalent sound pressure levels of sound signals.


- ***wavfile.py***

    Contains a class to handle operations with WAV audio files. 


- ***weighting_functions.py***

    Functions related to A- and C- weighting of sound signals.
    This module is designed to compy with IEC 61672-1:2013 [[2](#iec61672)]


- ***wintaur.py***

    Functions to interact with WinTAur Lite (Not publicly available yet).
    
    The file **configspec.aurlite** contains the required file structure of the input files.


### pySQAT sub-package
Translation layer to run SQAT in Python. This sub-package includes a licensed copy of SQAT v1.3 [[3](#greco2023)].

IMPORTANT: to use pySQAT, and the required [matlabengine](https://pypi.org/project/matlabengine/) package, an activated installation of [MATLAB](https://www.mathworks.com/products/matlab.html) is required.\
The authors recommend manually installing the matlabengine version compatible with your MATLAB and Python versions. See the [PyPI: matlabengine version history](https://pypi.org/project/matlabengine/#history) for more information about compatibility of the releases.


## Copyright Notices

Copyright 2026 Josephine Pockelé
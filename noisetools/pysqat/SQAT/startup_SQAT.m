function startup_SQAT(bp)
% function startup_SQAT(bp)
%
% This scripts initialises the toolbox. As recommended by the authors, the
%   added paths will be removed from the MATLAB directories when MATLAB is
%   closed. This means that startup_SQAT needs to be run once after MATLAB
%   has started.
%
% Author: Alejandro Osses
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Copyright statement: This file is part of the SQAT toolbox and is subject
% to the GPL-3.0 license, as detailed in <licenses/gpl-3.0.txt> in the SQAT
% repository root. Some files in SQAT carry a different license, always
% stated in their own header; where this file depends on them, the combined
% work remains governed by the GPL-3.0.
%
% As per the licensing information, this file is provided "as is", WITHOUT
% WARRANTY OF ANY KIND, express or implied, including but not limited to the
% warranties of MERCHANTABILITY and FITNESS FOR A PARTICULAR PURPOSE.
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

if nargin == 0
    bp = [fileparts(mfilename('fullpath')) filesep]; % obtains the folder where this script is
end

main_dirs = { 'psychoacoustic_metrics', ...
              'sound_level_meter', ...
              'utilities', ...
              'licenses'};

for i_dir = 1:length(main_dirs)
    main_dir_i = [bp main_dirs{i_dir} filesep];
    if exist(main_dir_i,'dir')
        bAdd = 1;
        switch main_dirs{i_dir}
            case 'sound_level_meter'
                bAdd = ~exist('Do_SLM.m','file'); % avoids adding the folder twice
        end
        if bAdd
            addpath([bp main_dirs{i_dir}]);
            fprintf('%s.m: Main dir added to path:\n \t%s\n', mfilename, main_dir_i);
        end
    end
end

L_main        = [bp 'psychoacoustic_metrics' filesep 'Loudness_ISO532_1'             filesep];
R_main        = [bp 'psychoacoustic_metrics' filesep 'Roughness_Daniel1997'          filesep];
FS_main       = [bp 'psychoacoustic_metrics' filesep 'FluctuationStrength_Osses2016' filesep];
S_main        = [bp 'psychoacoustic_metrics' filesep 'Sharpness_DIN45692'            filesep];
T_main        = [bp 'psychoacoustic_metrics' filesep 'Tonality_Aures1985'            filesep];
PA_More_main       = [bp 'psychoacoustic_metrics' filesep 'PsychoacousticAnnoyance_More2010'    filesep];
PA_Di_main         = [bp 'psychoacoustic_metrics' filesep 'PsychoacousticAnnoyance_Di2016'      filesep];
PA_Zwicker_main    = [bp 'psychoacoustic_metrics' filesep 'PsychoacousticAnnoyance_Zwicker1999' filesep];
PA_Widmann_main    = [bp 'psychoacoustic_metrics' filesep 'PsychoacousticAnnoyance_Widmann1992' filesep];

EPNL_main        = [bp 'psychoacoustic_metrics' filesep 'EPNL_FAR_Part36' filesep];
EPNL_helper        = [bp 'psychoacoustic_metrics' filesep 'EPNL_FAR_Part36' filesep 'helper' filesep];

ECMA418_2_helper       = [bp 'utilities' filesep 'ECMA418_2' filesep];

Loudness_ECMA418_2_main        = [bp 'psychoacoustic_metrics' filesep 'Loudness_ECMA418_2'          filesep];
Roughness_ECMA418_2_main        = [bp 'psychoacoustic_metrics' filesep 'Roughness_ECMA418_2'          filesep];
Tonality_ECMA418_2_main        = [bp 'psychoacoustic_metrics' filesep 'Tonality_ECMA418_2'          filesep];

bAdd = ~exist('Loudness_ISO532_1.m','file');
if bAdd
    addpath(L_main);
end

bAdd = ~exist('Roughness_Daniel1997.m','file');
if bAdd
    addpath(R_main);
end

bAdd = ~exist('FluctuationStrength_Osses2016.m','file');
if bAdd
    addpath(FS_main);
end

bAdd = ~exist('Sharpness_DIN45692.m','file');
if bAdd
    addpath(S_main);
end

bAdd = ~exist('Tonality_Aures1985.m','file');
if bAdd
    addpath(T_main);
end

bAdd = ~exist('PsychoacousticAnnoyance_Zwicker1999.m','file');
if bAdd
    addpath(PA_Zwicker_main);
end

bAdd = ~exist('PsychoacousticAnnoyance_Widmann1992.m','file');
if bAdd
    addpath(PA_Widmann_main);
end

bAdd = ~exist('PsychoacousticAnnoyance_More2010.m','file');
if bAdd
    addpath(PA_More_main);
end

bAdd = ~exist('PsychoacousticAnnoyance_Di2016.m','file');
if bAdd
    addpath(PA_Di_main);
end

bAdd = ~exist('EPNL_FAR_Part36.m','file');
if bAdd
    addpath(EPNL_main);
end

bAdd = ~exist('get_PNL.m','file');
if bAdd
    addpath(EPNL_helper);
end

bAdd = ~exist('ShmBasisLoudness.m','file');
if bAdd
    addpath(ECMA418_2_helper);
end

bAdd = ~exist('Loudness_ECMA418_2.m','file');
if bAdd
    addpath(Loudness_ECMA418_2_main);
end

bAdd = ~exist('Roughness_ECMA418_2.m','file');
if bAdd
    addpath(Roughness_ECMA418_2_main);
end

bAdd = ~exist('Tonality_ECMA418_2.m','file');
if bAdd
    addpath(Tonality_ECMA418_2_main);
end

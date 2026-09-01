""" Analysis code for the conference paper ‘Influence of Ambient Noise in Sound Quality Assessment of
    Auralised Wind Turbine Noise’ [1]_.

References
----------
.. [1] J. S. Pockelé and R. Merino-Martinez, ‘Influence of Ambient Noise in Sound Quality Assessment of
    Auralised Wind Turbine Noise’, in 11th Edition of the International Conferences on Wind Turbine Noise:
    Conference Proceedings, Copenhagen, Denmark, Jun. 2025. doi: 10.11581/08042886-DEA0-4511-B4BD-6C5403125735.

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

from noisetools.pysqat import loudness_to_loudnesslevel, PySQAT
from noisetools.sound_levels import ospl
from noisetools.wavfile import WavFile
import matplotlib.pyplot as plt
import scipy.stats as spstat
import pandas as pd
import numpy as np
import os

# Plotting parameters.
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 16
viridis = plt.get_cmap()


if __name__ == '__main__':
    # ==================================================================================================================
    # Use SQAT to calculate the sound quality metrics of all .wav files in the selection.
    # ==================================================================================================================
    sqat = PySQAT()
    sqat.process_directory_pa(os.path.abspath('validation/selection/rec'), 'zwicker1999')
    sqat.process_directory_pa(os.path.abspath('validation/selection/sim'), 'zwicker1999')
    sqat.process_directory_pa(os.path.abspath('validation/selection/bgn'), 'zwicker1999')
    sqat.process_directory_pa(os.path.abspath('validation/selection/sim_bgn'), 'zwicker1999')
    sqat.stop_sqat()

    # ==================================================================================================================
    # Collect the data from the individual csv outputs from PySQAT, into one big DataFrame.
    # ==================================================================================================================
    selection = pd.read_csv('validation/selection/selection.csv', index_col=0)
    ts = 1.

    idx = pd.MultiIndex.from_arrays([[], [], []], names=['pos', 'dte', 'ws', ])
    df = pd.DataFrame(index=idx, dtype=float,
                      columns=['snra',
                               'Lpa rec mean', 'Lpa sim mean', 'Lpa sim_bgn mean', 'Lpa bgn mean',
                               'Ln rec mean', 'Ln sim mean', 'Ln sim_bgn mean', 'Ln bgn mean',
                               'Lr rec mean', 'Lr sim mean', 'Lr sim_bgn mean', 'Lr bgn mean',
                               ]
                      )

    # Go through the 4 IEC positions.
    for pos in (1, 2, 3, 4):
        # Go through 15 and 23 Oct. data.
        for dte in (15, 23):
            # Go through the range of available wind speed bins.
            for ws in {15: (5, 6, 7, 8, 9, 10), 23: (6, 7, 8, 9)}[dte]:
                # Get the correct interval number.
                interval = selection.loc[(selection['dte'] == dte) & (selection['ws bin'] == ws), 'interval'].iloc[0]
                # Generate the full filename of the .wav and .csv file.
                fname = f'{dte}_{str(ws).zfill(2)}_{interval}_iec{pos}'
                # Create the index for the DataFrame.
                idx = (pos, dte, ws)

                # Calculate A-weighted signal-to-noise ratio.
                wav_bgn = WavFile(f'validation/selection/bgn/{dte}_interval{interval}_iec{pos}.wav')
                wav_sim = WavFile(f'validation/selection/sim/{fname}.wav')

                spla_bgn = ospl(wav_bgn.sig, wav_bgn.fs, 'A')
                spla_sim = ospl(wav_sim.sig, wav_sim.fs, 'A')

                df.loc[idx, 'snra'] = spla_sim - spla_bgn

                # Process the SQAT results.
                sqat_rec = pd.read_csv(f'validation/selection/rec/{fname}.csv',
                                       index_col=0
                                       )
                sqat_sim = pd.read_csv(f'validation/selection/sim/{fname}.csv',
                                       index_col=0
                                       )
                sqat_sim_bgn = pd.read_csv(f'validation/selection/sim_bgn/{fname}.csv',
                                           index_col=0
                                           )
                sqat_bgn = pd.read_csv(f'validation/selection/bgn/{dte}_interval{interval}_iec{pos}.csv',
                                       index_col=0
                                       )

                # Log of Psycho-acoustic annoyance
                df.loc[idx, 'Lpa rec mean'] = 10 * np.log10(10 * sqat_rec.loc[ts:, 'PA'].mean())
                df.loc[idx, 'Lpa sim mean'] = 10 * np.log10(10 * sqat_sim.loc[ts:, 'PA'].mean())
                df.loc[idx, 'Lpa sim_bgn mean'] = 10 * np.log10(10 * sqat_sim_bgn.loc[ts:, 'PA'].mean())
                df.loc[idx, 'Lpa bgn mean'] = 10 * np.log10(10 * sqat_bgn.loc[ts:, 'PA'].mean())

                # Loudness
                df.loc[idx, 'Ln rec mean'] = loudness_to_loudnesslevel(sqat_rec.loc[ts:, 'L']).mean()
                df.loc[idx, 'Ln sim mean'] = loudness_to_loudnesslevel(sqat_sim.loc[ts:, 'L']).mean()
                df.loc[idx, 'Ln sim_bgn mean'] = loudness_to_loudnesslevel(sqat_sim_bgn.loc[ts:, 'L']).mean()
                df.loc[idx, 'Ln bgn mean'] = loudness_to_loudnesslevel(sqat_bgn.loc[ts:, 'L']).mean()

                # Log of Roughness
                df.loc[idx, 'Lr rec mean'] = 10 * np.log10(10 * sqat_rec.loc[ts:, 'R'].mean())
                df.loc[idx, 'Lr sim mean'] = 10 * np.log10(10 * sqat_sim.loc[ts:, 'R'].mean())
                df.loc[idx, 'Lr sim_bgn mean'] = 10 * np.log10(10 * sqat_sim_bgn.loc[ts:, 'R'].mean())
                df.loc[idx, 'Lr bgn mean'] = 10 * np.log10(10 * sqat_bgn.loc[ts:, 'R'].mean())

    # # Save and/or read the SQM data
    # df.to_csv('selection/sqm_res.csv')
    # df = pd.read_csv('selection/sqm_res.csv', index_col=[0, 1, 2])

    # ==================================================================================================================
    # Do the Least-Squares Analysis and generate the plots for the paper.
    # ==================================================================================================================
    dx = 0.05
    xlim = [-6, 16]
    xoffset = 5

    snr_plt = np.linspace(*xlim, num=100).reshape((-1, 1)) - xoffset

    # Go through the relevant metrics for the paper.
    for metric in ('Lpa', 'Ln', 'Lr'):
        # Preset the plot settings.
        ylim = {'PA': [-4, 8], 'Lpa': [-.75, 2.75], 'Ln': [-2.5, 8.5], 'R': [-.02, .03], 'Lr': [-1.25, 3.25]}[metric]
        ylabel = {'PA': 'PA', 'Lpa': '10 $\\cdot$ log$_{_{10}}$(10 $\\cdot$ PA$_\\text{mean}$) (-)',
                  'Ln': 'L$_\\text{N,mean}$ (phon)',
                  'R': 'R', 'Lr': '10 $\\cdot$ log$_{_{10}}$(10 $\\cdot$ R$_\\text{mean}$) (-)'}[metric]

        plt.figure(f'{metric} vs snra', figsize=(10.4, 4.8))
        print(f'{metric} vs snra')

        # Do the least-squares process using both dates "secondary date" (ie the date predicted using a delta).
        for di, secondary_dte in enumerate((23, 15)):
            # Gather the signal-to-noise ratios and center the values for the LS analysis.
            snr = df['snra'].to_numpy().reshape((-1, 1)) - xoffset
            # Create a filter for data from the secondary date.
            dte_fltr = (df.index.get_level_values('dte') == secondary_dte).astype(int).reshape((-1, 1))

            # Create the A-matrix for the least-squares analyses.
            a = np.concatenate([snr, snr * dte_fltr, np.ones(snr.shape), dte_fltr, ], axis=1)

            # Apply the least-squares to the simulations without BGN.
            y_1 = (df[f'{metric} rec mean'] - df[f'{metric} sim mean']).to_numpy().reshape((-1, 1))
            x_hat_1 = np.linalg.inv(a.T @ a) @ a.T @ y_1
            # Obtain predicted values at the data points and calculate the error vector.
            y_hat_1 = a @ x_hat_1
            e_hat_1 = y_1 - y_hat_1
            # Using the prediction errors, estimate the measurement precision.
            sigma2_y_1 = ((e_hat_1.T @ e_hat_1) / (y_1.size - a.shape[1]))[0, 0]
            qx_1 = sigma2_y_1 * np.linalg.inv(a.T @ a)
            # Estimate the precision of the prediction.
            sigma_x_1 = np.sqrt(np.diag(qx_1))
            # Apply the t-test to obtain the p-value.
            t_1 = np.abs(x_hat_1.flatten()) / sigma_x_1
            p_1 = 1 - spstat.t.cdf(t_1, y_1.size - a.shape[1])
            # Calculate the adjusted R-squared.
            r2_1 = 1 - np.sum((y_1 - y_hat_1)**2) / np.sum((y_1 - np.mean(y_1)) ** 2)
            r2_1 = 1 - (1 - r2_1) * (y_1.size - 1) / (y_1.size - a.shape[1] - 2)

            # Repeat the full procedure for the simulations with added BGN.
            y_2 = (df[f'{metric} rec mean'] - df[f'{metric} sim_bgn mean']).to_numpy().reshape((-1, 1))
            x_hat_2 = np.linalg.inv(a.T @ a) @ a.T @ y_2
            y_hat_2 = a @ x_hat_2
            e_hat_2 = y_2 - y_hat_2
            sigma2_y_2 = ((e_hat_2.T @ e_hat_2) / (y_2.size - a.shape[1]))[0, 0]
            qx_2 = sigma2_y_2 * np.linalg.inv(a.T @ a)
            sigma_x_2 = np.sqrt(np.diag(qx_2))
            t_2 = np.abs(x_hat_2.flatten()) / sigma_x_2
            p_2 = 1 - spstat.t.cdf(t_2, y_2.size - a.shape[1])
            r2_2 = 1 - np.sum((y_2 - y_hat_2)**2) / np.sum((y_2 - np.mean(y_2)) ** 2)
            r2_2 = 1 - (1 - r2_2) * (y_2.size - 1) / (y_2.size - a.shape[1] - 2)

            # Only plot the data from the baseline date.
            dte_select = df.index.get_level_values('dte') != secondary_dte
            # Plot the data points without BGN.
            plt.errorbar(df.loc[dte_select, 'snra'] - dx,
                         df.loc[dte_select, f'{metric} rec mean'] - df.loc[dte_select, f'{metric} sim mean'],
                         yerr=np.sqrt(sigma2_y_1),
                         fmt={15: 'v', 23: '^'}[secondary_dte], capsize=4, color=viridis(.2),)
            # Plot the data points with BGN.
            plt.errorbar(df.loc[dte_select, 'snra'] + dx,
                         df.loc[dte_select, f'{metric} rec mean'] - df.loc[dte_select, f'{metric} sim_bgn mean'],
                         yerr=np.sqrt(sigma2_y_2),
                         fmt={15: 'v', 23: '^'}[secondary_dte], capsize=4, color=viridis(.8),)

            # Only plot the least-squares result for the current baseline date.
            fltr = snr_plt + xoffset >= xoffset if di else snr_plt + xoffset <= xoffset
            snr_fltr = snr_plt[fltr].reshape((-1, 1))

            # Generate the A-matrix for plotting.
            a_plt = np.concatenate([snr_fltr, np.zeros(snr_fltr.shape),
                                    np.ones(snr_fltr.shape), np.zeros(snr_fltr.shape),
                                    ], axis=1
                                   )
            # Plot both least-squares slopes.
            plt.plot(snr_fltr + xoffset, a_plt @ x_hat_1, color=viridis(.2), zorder=100)
            plt.plot(snr_fltr + xoffset, a_plt @ x_hat_2, color=viridis(.8), zorder=100)

            # Calculate the lowest possible prediction at 1 std.
            bot_line_1 = [(x_hat_1[0] + sigma_x_1[0]) * snr_fltr.flatten() + (x_hat_1[2] - sigma_x_1[2]),
                          (x_hat_1[0] - sigma_x_1[0]) * snr_fltr.flatten() + (x_hat_1[2] - sigma_x_1[2])]
            # Calculate the highest possible prediction at 1 std.
            top_line_1 = [(x_hat_1[0] + sigma_x_1[0]) * snr_fltr.flatten() + (x_hat_1[2] + sigma_x_1[2]),
                          (x_hat_1[0] - sigma_x_1[0]) * snr_fltr.flatten() + (x_hat_1[2] + sigma_x_1[2])]
            # Plot the outermost error at 1 std.
            plt.fill_between(snr_fltr.flatten() + xoffset, np.min(bot_line_1, axis=0), np.max(top_line_1, axis=0),
                             color=viridis(.2), alpha=0.2,
                             )

            # Repeat the procedure for the case with BGN.
            bot_line_2 = [(x_hat_2[0] + sigma_x_2[0]) * snr_fltr.flatten() + (x_hat_2[2] - sigma_x_2[2]),
                          (x_hat_2[0] - sigma_x_2[0]) * snr_fltr.flatten() + (x_hat_2[2] - sigma_x_2[2])]
            top_line_2 = [(x_hat_2[0] + sigma_x_2[0]) * snr_fltr.flatten() + (x_hat_2[2] + sigma_x_2[2]),
                          (x_hat_2[0] - sigma_x_2[0]) * snr_fltr.flatten() + (x_hat_2[2] + sigma_x_2[2])]
            plt.fill_between(snr_fltr.flatten() + xoffset, np.min(bot_line_2, axis=0), np.max(top_line_2, axis=0),
                             color=viridis(.8), alpha=0.2,
                             )

            # Output relevant information to the terminal.
            print((23, 15)[di - 1], 'w/o  BGN\t', np.round(x_hat_1.flatten(), 4), '\t', np.round(p_1, 3), round(r2_1, 3))
            print((23, 15)[di - 1], 'with BGN\t', np.round(x_hat_2.flatten(), 4), '\t', np.round(p_2, 3), round(r2_2, 3))

        # Generate the legend.
        plt.errorbar(-1000, -1000, yerr=1, fmt='k^', capsize=4, label='Road BGN')
        plt.errorbar(-1000, -1000, yerr=1, fmt='kv', capsize=4, label='Fjord BGN')
        plt.plot(-1000, -1000, 'o', color=viridis(.2), label='No added BGN')
        plt.plot(-1000, -1000, 'o', color=viridis(.8), label='With added BGN')
        plt.plot(-1000, -1000, 'k-', label='LS Fit')
        plt.legend(loc='center left', bbox_to_anchor=(1, .5))

        # Plot a line at delta_metric = 0.
        plt.plot(xlim, [0, 0], 'k')

        # Final plot settings
        plt.xlim(*xlim)
        plt.ylim(*ylim)
        plt.xlabel('SNR$_\\text{A}$ (dBA)')
        plt.ylabel(f'$\\Delta${ylabel}')
        plt.subplots_adjust(.09, .13, .76, .98)
        plt.grid()

        print()

    plt.show()

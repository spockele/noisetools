from noisetools.pysqat import loudness_to_loudnesslevel
from noisetools.sound_levels import ospl
from noisetools.wavfile import WavFile
import matplotlib.pyplot as plt
import scipy.stats as spstat
import pandas as pd
import numpy as np


plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 16
viridis = plt.get_cmap()


def collect_sqm_data():
    selection = pd.read_csv('validation/selection/selection.csv', index_col=0)
    ts = 1.

    idx = pd.MultiIndex.from_arrays([[], [], []], names=['pos', 'dte', 'ws', ])
    df = pd.DataFrame(index=idx, dtype=float,
                      columns=['snr', 'snra',
                               'PA rec mean', 'PA sim mean', 'PA sim_bgn mean', 'PA bgn mean',
                               'Lpa rec mean', 'Lpa sim mean', 'Lpa sim_bgn mean', 'Lpa bgn mean',
                               'Ln rec mean', 'Ln sim mean', 'Ln sim_bgn mean', 'Ln bgn mean',
                               'R rec mean', 'R sim mean', 'R sim_bgn mean', 'R bgn mean',
                               ]
                      )

    for pos in (1, 2, 3, 4):
        for dte in (15, 23):
            for ws in {15: (5, 6, 7, 8, 9, 10), 23: (6, 7, 8, 9)}[dte]:
                interval = selection.loc[(selection['dte'] == dte) & (selection['ws bin'] == ws), 'interval'].iloc[0]
                fname = f'{dte}_{str(ws).zfill(2)}_{interval}_iec{pos}'
                idx = (pos, dte, ws)

                # ------------------------------------------------------------------------------------------------------
                # Signal-to-noise ratios
                # ------------------------------------------------------------------------------------------------------
                wav_bgn = WavFile(f'validation/selection/bgn/{dte}_interval{interval}_iec{pos}.wav')
                wav_sim = WavFile(f'validation/selection/sim/{fname}.wav')

                spl_bgn = ospl(wav_bgn.wav_left, wav_bgn.fs, )
                spl_sim = ospl(wav_sim.wav_left, wav_sim.fs, )

                df.loc[idx, 'snr'] = spl_sim - spl_bgn

                spla_bgn = ospl(wav_bgn.wav_left, wav_bgn.fs, 'A')
                spla_sim = ospl(wav_sim.wav_left, wav_sim.fs, 'A')

                df.loc[idx, 'snra'] = spla_sim - spla_bgn

                # ------------------------------------------------------------------------------------------------------
                # SQAT results
                # ------------------------------------------------------------------------------------------------------
                sqat_rec = pd.read_csv(f'validation/selection/rec/{fname}.csv', index_col=0)
                sqat_sim = pd.read_csv(f'validation/selection/sim/{fname}.csv', index_col=0)
                sqat_sim_bgn = pd.read_csv(f'validation/selection/sim_bgn/{fname}.csv', index_col=0)
                sqat_bgn = pd.read_csv(f'validation/selection/bgn/{dte}_interval{interval}_iec{pos}.csv',
                                       index_col=0)

                # Psycho-acoustic annoyance
                df.loc[idx, 'PA rec mean'] = sqat_rec.loc[ts:, 'PA'].mean()
                df.loc[idx, 'PA sim mean'] = sqat_sim.loc[ts:, 'PA'].mean()
                df.loc[idx, 'PA sim_bgn mean'] = sqat_sim_bgn.loc[ts:, 'PA'].mean()
                df.loc[idx, 'PA bgn mean'] = sqat_bgn.loc[ts:, 'PA'].mean()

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

                # Roughness
                df.loc[idx, 'R rec mean'] = sqat_rec.loc[ts:, 'R'].mean()
                df.loc[idx, 'R sim mean'] = sqat_sim.loc[ts:, 'R'].mean()
                df.loc[idx, 'R sim_bgn mean'] = sqat_sim_bgn.loc[ts:, 'R'].mean()
                df.loc[idx, 'R bgn mean'] = sqat_bgn.loc[ts:, 'R'].mean()

                df.loc[idx, 'Lr rec mean'] = 10 * np.log10(10 * sqat_rec.loc[ts:, 'R'].mean())
                df.loc[idx, 'Lr sim mean'] = 10 * np.log10(10 * sqat_sim.loc[ts:, 'R'].mean())
                df.loc[idx, 'Lr sim_bgn mean'] = 10 * np.log10(10 * sqat_sim_bgn.loc[ts:, 'R'].mean())
                df.loc[idx, 'Lr bgn mean'] = 10 * np.log10(10 * sqat_bgn.loc[ts:, 'R'].mean())

    df.to_csv('validation/selection/sqm_res.csv')


def sqm_result_plots():
    df = pd.read_csv('validation/selection/sqm_res.csv', index_col=[0, 1, 2])

    x_metric = 'snra'
    dx = 0.05
    xlim = [-6, 16]
    xoffset = 5
    xlabel = 'SNR$_A$ (dBA)'

    for metric in ('Lpa', 'Ln', 'Lr'):
        ylim = {'PA': [-4, 8], 'Lpa': [-.75, 2.75], 'Ln': [-2.5, 8.5], 'R': [-.02, .03], 'Lr': [-1.25, 3.25]}[metric]
        ylabel = {'PA': 'PA', 'Lpa': '10 $\\cdot$ log$_{_{10}}$(10 $\\cdot$ PA$_{_{mean}}$) (-)',
                  'Ln': 'L$_{_{N,mean}}$ (phon)',
                  'R': 'R', 'Lr': '10 $\\cdot$ log$_{_{10}}$(10 $\\cdot$ R$_{_{mean}}$) (-)'}[metric]

        plt.figure(f'{metric} vs {x_metric}', figsize=(9.6, 4.8))
        print(f'{metric} vs {x_metric}')

        for di, secondary_dte in enumerate((23, 15)):
            y_1 = (df[f'{metric} rec mean'] - df[f'{metric} sim mean']).to_numpy().reshape((-1, 1))
            y_2 = (df[f'{metric} rec mean'] - df[f'{metric} sim_bgn mean']).to_numpy().reshape((-1, 1))

            snr = df[x_metric].to_numpy().reshape((-1, 1)) - xoffset
            dte_fltr = (df.index.get_level_values('dte') == secondary_dte).astype(int).reshape((-1, 1))

            a = np.concatenate([snr, snr * dte_fltr, np.ones(snr.shape), dte_fltr, ], axis=1)

            x_hat_1 = np.linalg.inv(a.T @ a) @ a.T @ y_1
            y_hat_1 = a @ x_hat_1

            e_hat_1 = y_1 - y_hat_1
            sigma2_y_1 = ((e_hat_1.T @ e_hat_1) / (y_1.size - a.shape[1]))[0, 0]
            qx_1 = sigma2_y_1 * np.linalg.inv(a.T @ a)
            sigma_x_1 = np.sqrt(np.diag(qx_1))
            t_1 = np.abs(x_hat_1.flatten()) / sigma_x_1
            p_1 = 1 - spstat.t.cdf(t_1, y_1.size - a.shape[1])

            r2_1 = 1 - np.sum((y_1 - y_hat_1)**2) / np.sum((y_1 - np.mean(y_1)) ** 2)
            r2_1 = 1 - (1 - r2_1) * (y_1.size - 1) / (y_1.size - a.shape[1] - 2)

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

            if di:
                dte_15 = df.index.get_level_values('dte') == 15
                plt.errorbar(df.loc[dte_15, x_metric] - dx,
                             df.loc[dte_15, f'{metric} rec mean'] - df.loc[dte_15, f'{metric} sim mean'],
                             yerr=np.sqrt(sigma2_y_1),
                             fmt='^', capsize=4, color=viridis(.2),)
                plt.errorbar(df.loc[dte_15, x_metric] + dx,
                             df.loc[dte_15, f'{metric} rec mean'] - df.loc[dte_15, f'{metric} sim_bgn mean'],
                             yerr=np.sqrt(sigma2_y_1),
                             fmt='^', capsize=4, color=viridis(.8),)

                dte_23 = df.index.get_level_values('dte') == 23
                plt.errorbar(df.loc[dte_23, x_metric] - dx,
                             df.loc[dte_23, f'{metric} rec mean'] - df.loc[dte_23, f'{metric} sim mean'],
                             yerr=np.sqrt(sigma2_y_2),
                             fmt='v', capsize=4, color=viridis(.2),)
                plt.errorbar(df.loc[dte_23, x_metric] + dx,
                             df.loc[dte_23, f'{metric} rec mean'] - df.loc[dte_23, f'{metric} sim_bgn mean'],
                             yerr=np.sqrt(sigma2_y_2),
                             fmt='v', capsize=4, color=viridis(.8),)

            snr_plt = np.linspace(*xlim, num=100).reshape((-1, 1)) - xoffset

            fltr = snr_plt + xoffset >= xoffset if di else snr_plt + xoffset <= xoffset
            snr_fltr = snr_plt[fltr].reshape((-1, 1))

            a_plt = np.concatenate([snr_fltr, np.zeros(snr_fltr.shape),
                                    np.ones(snr_fltr.shape), np.zeros(snr_fltr.shape),
                                    ], axis=1
                                   )

            plt.plot(snr_fltr + xoffset, a_plt @ x_hat_1, color=viridis(.2), zorder=100)
            plt.plot(snr_fltr + xoffset, a_plt @ x_hat_2, color=viridis(.8), zorder=100)

            bot_line_1 = [(x_hat_1[0] + sigma_x_1[0]) * snr_fltr.flatten() + (x_hat_1[2] - sigma_x_1[2]),
                          (x_hat_1[0] - sigma_x_1[0]) * snr_fltr.flatten() + (x_hat_1[2] - sigma_x_1[2])]
            top_line_1 = [(x_hat_1[0] + sigma_x_1[0]) * snr_fltr.flatten() + (x_hat_1[2] + sigma_x_1[2]),
                          (x_hat_1[0] - sigma_x_1[0]) * snr_fltr.flatten() + (x_hat_1[2] + sigma_x_1[2])]

            plt.fill_between(snr_fltr.flatten() + xoffset, np.min(bot_line_1, axis=0), np.max(top_line_1, axis=0),
                             color=viridis(.2), alpha=0.2,
                             )

            bot_line_2 = [(x_hat_2[0] + sigma_x_2[0]) * snr_fltr.flatten() + (x_hat_2[2] - sigma_x_2[2]),
                          (x_hat_2[0] - sigma_x_2[0]) * snr_fltr.flatten() + (x_hat_2[2] - sigma_x_2[2])]
            top_line_2 = [(x_hat_2[0] + sigma_x_2[0]) * snr_fltr.flatten() + (x_hat_2[2] + sigma_x_2[2]),
                          (x_hat_2[0] - sigma_x_2[0]) * snr_fltr.flatten() + (x_hat_2[2] + sigma_x_2[2])]

            plt.fill_between(snr_fltr.flatten() + xoffset, np.min(bot_line_2, axis=0), np.max(top_line_2, axis=0),
                             color=viridis(.8), alpha=0.2,
                             )

            print((23, 15)[di - 1], 'w/o  BGN\t', np.round(x_hat_1.flatten(), 4), '\t', np.round(p_1, 3), round(r2_1, 3))
            print((23, 15)[di - 1], 'with BGN\t', np.round(x_hat_2.flatten(), 4), '\t', np.round(p_2, 3), round(r2_2, 3))

        plt.errorbar(-1000, -1000, yerr=1, fmt='k^', capsize=4, label='15 Oct.')
        plt.errorbar(-1000, -1000, yerr=1, fmt='kv', capsize=4, label='23 Oct.')
        plt.plot(-1000, -1000, 'o', color=viridis(.2), label='No BGN')
        plt.plot(-1000, -1000, 'o', color=viridis(.8), label='With BGN')
        plt.plot(-1000, -1000, 'k-', label='LS Fit')

        plt.legend(loc='center left', bbox_to_anchor=(1, .5))
        plt.xlim(*xlim)
        plt.ylim(*ylim)
        plt.xlabel(xlabel)
        plt.ylabel(f'$\\Delta${ylabel}')
        plt.subplots_adjust(.09, .13, .8, .98)
        plt.grid()

        print()

    plt.show()


def le_data_analysis():
    sqm_res = pd.read_csv('validation/selection/sqm_res.csv', index_col=[0, 1, 2], dtype=float)
    le_res = pd.read_csv('validation/bgn_le_data.csv', index_col=0)

    sqm_res.loc[:, 'dPA sim'] = sqm_res[f'Lpa rec mean'] - sqm_res[f'Lpa sim mean']
    sqm_res.loc[:, 'dPA sim_bgn'] = sqm_res[f'Lpa rec mean'] - sqm_res[f'Lpa sim_bgn mean']

    sqm_res.loc[:, 'dLn sim'] = sqm_res[f'Ln rec mean'] - sqm_res[f'Ln sim mean']
    sqm_res.loc[:, 'dLn sim_bgn'] = sqm_res[f'Ln rec mean'] - sqm_res[f'Ln sim_bgn mean']

    sqm_res.loc[:, 'dLr sim'] = sqm_res[f'Lr rec mean'] - sqm_res[f'Lr sim mean']
    sqm_res.loc[:, 'dLr sim_bgn'] = sqm_res[f'Lr rec mean'] - sqm_res[f'Lr sim_bgn mean']

    le_sqm_res = pd.DataFrame(index=pd.MultiIndex.from_arrays([[], []], names=['pos', 'dte']),
                              columns=['LE sim mean', 'LE sim std', 'LE sim_bgn mean', 'LE sim_bgn std',
                                       'LE sim consistency mean', 'LE sim consistency std',
                                       'LE sim_bgn consistency mean', 'LE sim_bgn consistency std',
                                       'dPA sim', 'dPA sim_bgn', 'dLn sim', 'dLn sim_bgn', 'dLr sim', 'dLr sim_bgn', ],
                              dtype=float
                              )
    sqm_cols = ['dPA sim', 'dPA sim_bgn', 'dLn sim', 'dLn sim_bgn', 'dLr sim', 'dLr sim_bgn', ]

    nr = 35
    which_map = {'Left': 1, 'Right': -1, 'Equally Annoying': 0}

    cases = ((15, 7, 1), (15, 7, 4), (23, 7, 1), (23, 7, 4))

    for (dte, ws, pos) in cases:
        case_name = f'{dte}_{str(ws).zfill(2)}_iec{pos}'
        le_sqm_res.loc[(pos, dte), sqm_cols] = sqm_res.loc[(pos, dte, ws), sqm_cols]

        for sim_bgn in ('sim', 'sim_bgn'):
            if pos == 1:
                vals = np.zeros((nr, 2))
                for ri, rep in enumerate(('01', '02')):
                    difference_col = f'bgn-{case_name}_{sim_bgn}_{rep}-difference'
                    which_col = f'bgn-{case_name}_{sim_bgn}_{rep}-which'

                    diff = le_res[difference_col].to_numpy()
                    which = le_res[which_col].map(which_map).to_numpy()
                    vals[:, ri] = which * diff

                consistency = np.abs(vals[:, 0] - vals[:, 1])
                le_sqm_res.loc[(pos, dte), f'LE {sim_bgn} consistency mean'] = np.mean(consistency)
                le_sqm_res.loc[(pos, dte), f'LE {sim_bgn} consistency std'] = np.std(consistency)

            else:
                difference_col = f'bgn-{case_name}_{sim_bgn}-difference'
                which_col = f'bgn-{case_name}_{sim_bgn}-which'

                diff = le_res[difference_col].to_numpy().astype(float)
                which = le_res[which_col].map(which_map).to_numpy().astype(float)
                vals = which * diff

            le_sqm_res.loc[(pos, dte), f'LE {sim_bgn} mean'] = np.mean(vals)
            le_sqm_res.loc[(pos, dte), f'LE {sim_bgn} std'] = np.std(vals)

    le_sqm_res.to_csv('validation/selection/le_sqm_res.csv')

    plt.figure('Lpa vs LE', figsize=(7.2, 4.8))
    plt.errorbar(x=le_sqm_res.loc[(slice(None), 15), 'LE sim mean'],
                 xerr=le_sqm_res.loc[(slice(None), 15), 'LE sim std'] / np.sqrt(nr),
                 y=le_sqm_res.loc[(slice(None), 15), 'dPA sim'],
                 color=viridis(.2), fmt='^', capsize=4)
    plt.errorbar(x=le_sqm_res.loc[(slice(None), 15), 'LE sim_bgn mean'],
                 xerr=le_sqm_res.loc[(slice(None), 15), 'LE sim_bgn std'] / np.sqrt(nr),
                 y=le_sqm_res.loc[(slice(None), 15), 'dPA sim_bgn'],
                 color=viridis(.8), fmt='^', capsize=4)
    plt.errorbar(x=le_sqm_res.loc[(slice(None), 23), 'LE sim mean'],
                 xerr=le_sqm_res.loc[(slice(None), 23), 'LE sim std'] / np.sqrt(nr),
                 y=le_sqm_res.loc[(slice(None), 23), 'dPA sim'],
                 color=viridis(.2), fmt='v', capsize=4)
    plt.errorbar(x=le_sqm_res.loc[(slice(None), 23), 'LE sim_bgn mean'],
                 xerr=le_sqm_res.loc[(slice(None), 23), 'LE sim_bgn std'] / np.sqrt(nr),
                 y=le_sqm_res.loc[(slice(None), 23), 'dPA sim_bgn'],
                 color=viridis(.8), fmt='v', capsize=4)
    plt.ylim(-.75, 2.75)

    plt.errorbar(-1000, -1000, xerr=1, fmt='k^', capsize=4, label='15 Oct.')
    plt.errorbar(-1000, -1000, xerr=1, fmt='kv', capsize=4, label='23 Oct.')
    plt.plot(-1000, -1000, 'o', color=viridis(.2), label='No BGN')
    plt.plot(-1000, -1000, 'o', color=viridis(.8), label='With BGN')

    plt.subplots_adjust(.13, .13, .73, .98)
    plt.legend(loc='center left', bbox_to_anchor=(1, .5))
    plt.xlim(-.75, 3.75)
    plt.xlabel('Difference Rating (-)')
    plt.ylim(-.75, 2.75)
    plt.ylabel('$\\Delta$10 $\\cdot$ log$_{_{10}}$(10 $\\cdot$ PA$_{_{mean}}$) (-)')
    plt.grid()

    plt.show()


if __name__ == '__main__':
    # collect_sqm_data()
    # sqm_result_plots()
    le_data_analysis()

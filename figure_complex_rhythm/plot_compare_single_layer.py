import os
import sys
from scipy.signal import find_peaks
import math

curPath = os.path.abspath(os.path.dirname(__file__))
rootPath = os.path.split(curPath)[0]
sys.path.append(rootPath)

# Imports
import torch
# from TimeSeriesDataset import TimeSeriesDataset
# from EuESN_maml import EuESN_maml
from echotorch.datasets.TimeSeriesDataset import TimeSeriesDataset
import echotorch.nn.reservoir as etrs
import echotorch.utils
from torch.autograd import Variable
from torch.utils.data.dataloader import DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import time
import torch.nn.functional as F
import json
import random
from scipy.signal import butter, lfilter, hilbert
import seaborn as sns
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import gaussian_kde

save_path_EEG = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/EEG_spectrum'
# save_path = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/fixed_peak_width/saved_pt_files'
save_path = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/with_fb'
save_path_single_layer = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/single_layer'
# save_path = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results'
# os.makedirs(save_path)
save_path_figure = '/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/figure_2nd_jp'


save_fig = False
colors = ['#D4B4A1', '#80221E', '#80221E', '#AD7C59', '#B85C48', '#CABCAB']

blues = ['#115699', '#0E6DB3', '#5CAAD7', '#95C6DE']
reds = ['#8E0D29', '#BB1E38', '#D35B4D', '#F6BCA9']

plot_output = False
time_diff_error = False
plot_final_output = True
compare_w_and_wo_tactus = True


rhythm_patterns = ['10010', '1001001010']
# rhythm_patterns = ['1001001010']
# rhythm_patterns = ['10010']
# rhythm_patterns = ['10', '100', '1000']
scaled_ds_interbeat_intervals = [70 * 6, 75* 6, 80* 6, 85* 6, 90* 6, 95* 6, 100* 6]
# interbeat_intervals = [70 * 6, 75* 6, 80* 6]
interbeat_intervals = [70, 75, 80, 85, 90, 95, 100]
# interbeat_intervals = [100]
# interbeat_intervals = [540]


def calculate_ibis_from_output(input, threshold=30, height_threshold=20):
    # Find all peaks using scipy's find_peaks function
    peaks, _ = find_peaks(input, height=height_threshold)

    # Filter peaks: Ensure no peak is within the next 30 time steps of the previous one
    filtered_peaks = []
    last_peak = -threshold  # Initialize with a value far enough to allow the first peak

    for peak in peaks:
        if peak - last_peak >= threshold:
            filtered_peaks.append(peak)
            last_peak = peak

    # Convert filtered_peaks to a numpy array
    filtered_peaks = np.array(filtered_peaks)

    # Calculate the interbeat intervals (IBIs) using np.diff
    ibis = np.diff(filtered_peaks)
    actual_intervals = ibis

    return actual_intervals, filtered_peaks

def find_filtered_peaks(data, start_point, threshold):
    # Apply threshold after start_point
    start_point = start_point
    data_segment = data[start_point:]

    # Detect peaks by finding points where data is above the threshold
    peaks = np.where(data_segment > threshold)[0]

    # Apply filtering: remove peaks within the next 60 time steps after a detected peak
    filtered_peaks = []
    if len(peaks) > 0:
        last_peak = peaks[0]
        filtered_peaks.append(last_peak)

        for peak in peaks[1:]:
            if peak > last_peak + 100:
                filtered_peaks.append(peak)
                last_peak = peak

    # Convert the peak indices back to the original data indices
    filtered_peaks = [peak + start_point for peak in filtered_peaks]

    return np.array(filtered_peaks)


# Function to find closest peak and calculate error
def calculate_error(target_timing, output_timing_lst):
    closest_peak = min(output_timing_lst, key=lambda x: abs(x - target_timing))
    error = target_timing + 200 / 6 - closest_peak
    # error = target_timing - closest_peak
    return error * 6


def bandpass_filter(data, lowcut, highcut, fs, order=5):
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    # b = np.array(b).astype(np.float64)
    # a = np.array(a).astype(np.float64)
    # data = np.array(data.detach().cpu()).astype(np.float64)
    y = lfilter(b, a, data)
    return y

'''Time difference box plot'''
if time_diff_error:
    # Create a dataset to store errors for each pattern and interval
    error_data = []

    # Nested loop to calculate error for each pattern and interval
    for pattern in rhythm_patterns:
        for target_interval in interbeat_intervals:
            test_y = torch.load(f'{save_path}/target_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()
            y_complex_pred_out = torch.load(f'{save_path}/final_output({pattern})_{target_interval}.pt').squeeze(
                0).squeeze(-1).detach().cpu().numpy()
            start_sign = torch.load(f'{save_path}/tactus_start_pos({pattern})_{target_interval}.pt')

            _, target_timing_lst = calculate_ibis_from_output(test_y)
            _, output_timing_lst = calculate_ibis_from_output(y_complex_pred_out, threshold=100)

            target_timing_lst = target_timing_lst[(target_timing_lst > start_sign) & (target_timing_lst <= 12000)]
            output_timing_lst = output_timing_lst[(output_timing_lst > start_sign) & (output_timing_lst <= 12000)]

            error_lst = [calculate_error(target, output_timing_lst) for target in target_timing_lst]
            # print(len(target_timing_lst))
            # print(len(output_timing_lst))
            print(len(error_lst))
            print('ratio =', len(target_timing_lst) / len(output_timing_lst))
            # print('######################################')
            # exit()

            # Append the list of errors for each pattern and interval with corresponding label
            for error in error_lst:
                error_data.append({
                    'Error': abs(error),  # Using absolute value of error
                    'Pattern': pattern,
                    'Interval': int(target_interval * 6)
                })

    # Convert to a pandas DataFrame
    df = pd.DataFrame(error_data)

    # Ensure each box represents a target_interval for the corresponding pattern

    # Plot the box plot for each pattern
    for pattern in rhythm_patterns:
        subset = df[df['Pattern'] == pattern]
        plt.figure(figsize=(12, 6))

        # Create box plots where x-axis is the interval (target_interval)
        # sns.boxplot(x='Interval', y='Error', data=subset, palette='colorblind')  # Adjust color palette as needed
        sns.boxplot(x='Interval', y='Error', data=subset, color=reds[-1])  # Adjust color palette as needed

        # Add title for the pattern
        plt.title(f'Absolute Error Box Plot for Pattern {pattern}')
        plt.xticks(rotation=45)  # Rotate labels to prevent overlap
        plt.xlabel('Target Interval (ms)')
        plt.ylabel('Absolute Error (ms)')


        # Save each plot if needed
        if save_fig:
            plt.savefig(f'{save_path_figure}/motor_output_time_difference_box_plot_{pattern}.pdf', dpi=300)

        # Show each plot separately
        plt.show()


'''Plot the output and reference in different layers'''
if plot_output:
    # rhythm_pattern = '1001001010'
    for pattern in rhythm_patterns:
        for target_interval in interbeat_intervals:
            test_y = torch.load(f'{save_path_single_layer}/target_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(-1).detach().cpu().numpy()
            y_tatum_out = torch.load(f'{save_path_single_layer}/tatum_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(-1).detach().cpu().numpy()
            y_tactus_out = torch.load(f'{save_path_single_layer}/tactus_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(-1).detach().cpu().numpy()
            y_complex_pred_out = torch.load(f'{save_path_single_layer}/final_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(-1).detach().cpu().numpy()
            motor_state = torch.load(f'{save_path_single_layer}/motor_states({pattern})_{target_interval}.pt')
            start_sign = torch.load(f'{save_path_single_layer}/tactus_start_pos({pattern})_{target_interval}.pt')

            plt.figure(figsize=(20, 6))
            plt.plot(test_y.data, colors[3], label=f'complex_pattern_reference')
            plt.plot(y_tatum_out.data, colors[2], label=f'tatum_pred')
            plt.legend()
            plt.title(f'tatum_output({pattern})_{target_interval}')
            if save_fig:
                plt.savefig(f'{save_path_single_layer}/fig_tatum_output({pattern})_{target_interval}.png')
            plt.show()

            # plt.figure(figsize=(20, 6))
            # plt.plot(test_y.data, colors[3], label=f'complex_pattern_reference')
            # plt.plot(y_tactus_out * 10, colors[2], label=f'tactus_pred')
            # plt.legend()
            # plt.title(f'tactus_output({pattern})_{target_interval}')
            # if save_fig:
            #     plt.savefig(f'{save_path_single_layer}/fig_tactus_output({pattern})_{target_interval}.png')
            # plt.show()

            # plt.figure(figsize=(20, 6))
            # plt.plot(test_y.data, colors[3], label=f'complex_pattern_reference')
            # plt.plot(y_complex_pred_out.data, colors[2], label=f'motor_pred')
            # # plt.axhline(y=21, color='green', linestyle='--', label='y=20')
            # # for i in range(len(filtered_peaks)):
            # #     plt.axvline(x=filtered_peaks[i], color='green', linestyle='--')
            #
            # plt.legend()
            # plt.title(f'motor_output({pattern})_{target_interval}')
            # if save_fig:
            #     plt.savefig(f'{save_path_single_layer}/fig_motor_output({pattern})_{target_interval}.png')
            # plt.show()

'''IBI figures'''

### Final Ouptut (circle plot)
if plot_final_output:
    for pattern in rhythm_patterns:
        # Create a figure for each rhythm pattern
        num_intervals = len(interbeat_intervals)
        fig, axs = plt.subplots(1, num_intervals, figsize=(6 * num_intervals, 6), subplot_kw={'projection': 'polar'})
        fig.suptitle(f'Pattern: {pattern}', fontsize=16)  # Add a title for the whole figure

        for i, target_interval in enumerate(interbeat_intervals):
            y_complex_pred_out = torch.load(f'{save_path}/final_output({pattern})_{target_interval}.pt').squeeze(
                0).squeeze(-1).detach().cpu().numpy()
            start_sign = torch.load(f'{save_path}/tactus_start_pos({pattern})_{target_interval}.pt')

            motor_output_wo_tactus = torch.load(
                f'{save_path_single_layer}/tatum_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()

            threshold = 35
            if pattern == '10010' and target_interval == 95:
                threshold = 20
            elif pattern == '1001001010':
                threshold = 22

            filtered_peaks_with_tactus = find_filtered_peaks(y_complex_pred_out, start_sign, threshold=threshold)
            filtered_peaks_with_tactus = filtered_peaks_with_tactus[
                (filtered_peaks_with_tactus > start_sign) & (filtered_peaks_with_tactus <= 12000)]
            filtered_peaks_with_tactus = filtered_peaks_with_tactus - filtered_peaks_with_tactus[0]

            filtered_peaks_wo_tactus = find_filtered_peaks(motor_output_wo_tactus, start_sign, threshold=20)
            filtered_peaks_wo_tactus = filtered_peaks_wo_tactus[
                (filtered_peaks_wo_tactus > start_sign) & (filtered_peaks_wo_tactus <= 12000)]
            filtered_peaks_wo_tactus = filtered_peaks_wo_tactus - filtered_peaks_wo_tactus[0]

            whole_circle = len(pattern) * target_interval

            normalized_timings_with_tactus = [t % whole_circle / whole_circle for t in filtered_peaks_with_tactus]
            angles_with_tactus = [2 * np.pi * t for t in normalized_timings_with_tactus]
            angles_with_tactus = angles_with_tactus[1:]
            distances_with_tactus = [(filtered_peaks_with_tactus[i] - filtered_peaks_with_tactus[i - 1]) * 6 for i in
                                     range(1, len(filtered_peaks_with_tactus))]

            normalized_timings_wo_tactus = [t % whole_circle / whole_circle for t in filtered_peaks_wo_tactus]
            angles_wo_tactus = [2 * np.pi * t for t in normalized_timings_wo_tactus]
            angles_wo_tactus = angles_wo_tactus[1:]
            distances_wo_tactus = [(filtered_peaks_wo_tactus[i] - filtered_peaks_wo_tactus[i - 1]) * 6 for i in
                                   range(1, len(filtered_peaks_wo_tactus))]

            # Plot each peak as a point on the circle in the corresponding subplot
            ax = axs[i]  # Select the i-th subplot for the current interval

            lines1, = ax.plot(angles_with_tactus, distances_with_tactus, 'o', label='With Whole System',
                              markerfacecolor='None', markeredgecolor=reds[0], alpha=1)
            lines2, = ax.plot(angles_wo_tactus, distances_wo_tactus, 'o', label='With Single Layer',
                              markerfacecolor='None', markeredgecolor=blues[0], alpha=1)

            ax.legend()

            # Customize the angle labels to show radians
            ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2])
            ax.set_xticklabels(['0', r'$\frac{\pi}{2}$', r'$\pi$', r'$\frac{3\pi}{2}$'], color='black',
                               fontdict={'size': 12})
            ax.set_rlim(0, 2000)

            # Add title to each subplot
            ax.set_title(f'Pattern:{pattern} IBI:{int(target_interval * 6)}ms', va='bottom')

            # Find the positions of all '1's in the pattern
            positions = [i for i, char in enumerate(pattern) if char == '1']

            # Calculate the angle corresponding to each position
            radius_angles = [pos / len(pattern) * 2 * np.pi for pos in positions]

            # Plot vertical lines for each '1' in the pattern
            for radius_angle in radius_angles:
                ax.plot([radius_angle, radius_angle], [0, 2000], color='#01844F', linestyle='--', linewidth=1.5)

            # Find the positions of all '0's in the pattern
            positions = [i for i, char in enumerate(pattern) if char == '0']

            # Calculate the angle corresponding to each position
            radius_angles = [pos / len(pattern) * 2 * np.pi for pos in positions]

            # Plot vertical lines for each '1' in the pattern
            for radius_angle in radius_angles:
                ax.plot([radius_angle, radius_angle], [0, 2000], color='#01844F', linestyle=':', linewidth=1.5, alpha=0.5)



        # Save each figure for the current pattern
        if save_fig:
            plt.savefig(f'{save_path_figure}/fig_motor_output_dot_{pattern}.pdf', dpi=300)

        plt.show()




def get_flexible_near_elements_and_errors(whole_clock, radius_angles, angles_with_tactus, distances_with_tactus):
    # Ensure that the lengths of angles_with_tactus and distances_with_tactus are the same
    if len(angles_with_tactus) != len(distances_with_tactus):
        raise ValueError("angles_with_tactus and distances_with_tactus must have the same length.")

    # Calculate thresholds as half the distance between consecutive angles in radius_angles
    # thresholds = [(radius_angles[i] - (radius_angles[i + 1] - radius_angles[i]) / 2, (radius_angles[i + 1] - radius_angles[i]) / 2 + radius_angles[i]) for i in range(len(radius_angles) - 2)]
    # thresholds.append( ( radius_angles[-1] - (2 * math.pi - radius_angles[-1]) / 2, (2 * math.pi - radius_angles[-1]) / 2 + radius_angles[-1]) )
    thresholds = [((radius_angles[i] - (radius_angles[i + 1] - radius_angles[i]) / 2) % (2 * math.pi),
                   (radius_angles[i + 1] - radius_angles[i]) / 2 + radius_angles[i])
                  for i in range(len(radius_angles) - 1)]

    thresholds.append(((radius_angles[-1] - (radius_angles[0] + 2 * math.pi - radius_angles[-1]) / 2) % (2 * math.pi),
                       (radius_angles[0] + 2 * math.pi - radius_angles[-1]) / 2 + radius_angles[-1]))

    near_elements = []
    phase_shift_errors = []

    # Loop through each angle in angles_with_tactus
    for i, angle in enumerate(angles_with_tactus):
        # Check if the corresponding distance is larger than 10
        if distances_with_tactus[i] > 100:
            # Loop through each threshold range and corresponding radius_angle
            for j, (lower_threshold, upper_threshold) in enumerate(thresholds):
                # Handle wrapping case: if the lower threshold is greater than the upper threshold, meaning it wraps around 0
                if lower_threshold <= upper_threshold:
                    # Standard case: angle should be within the thresholds range
                    if lower_threshold <= angle <= upper_threshold:
                        closest_angle = radius_angles[j]
                        # Calculate the phase shift error
                        phase_shift_error = (angle - closest_angle) / (2 * math.pi) * whole_clock * 6
                        # Store the results
                        near_elements.append(closest_angle)
                        phase_shift_errors.append(phase_shift_error)
                        break
                else:
                    # Wrapping case: angle could be in two segments, one from lower_threshold to 2π and another from 0 to upper_threshold
                    if angle >= lower_threshold or angle <= upper_threshold:
                        closest_angle = radius_angles[j]
                        # Calculate the phase shift error
                        phase_shift_error = (angle - closest_angle) / (2 * math.pi) * whole_clock * 6
                        # Store the results
                        near_elements.append(closest_angle)
                        phase_shift_errors.append(phase_shift_error)
                        break  # Exit the loop once a match is found

    return near_elements, phase_shift_errors

# Collecting phase shift errors for each pattern
if compare_w_and_wo_tactus:
    for pattern_idx, pattern in enumerate(rhythm_patterns):

        pattern_length = len(pattern)
        # radius_angles = np.array([pos / pattern_length * 2 * np.pi for pos in pattern])  # Calculate angles for this pattern
        positions = [i for i, char in enumerate(pattern) if char == '1']

        # Calculate the angle corresponding to each position
        radius_angles = [pos / len(pattern) * 2 * np.pi for pos in positions]

        errors_by_interval_with_tactus = {}
        errors_by_interval_wo_tactus = {}

        # Loop through each target_interval
        for target_interval in interbeat_intervals:
            test_y = torch.load(f'{save_path}/target_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()
            y_complex_pred_out = torch.load(f'{save_path}/final_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()
            start_sign = torch.load(f'{save_path}/tactus_start_pos({pattern})_{target_interval}.pt')

            motor_output_wo_tactus = torch.load(
                f'{save_path_single_layer}/tatum_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()

            threshold = 35
            if pattern == '10010' and target_interval == 95:
                threshold = 20
            elif pattern == '1001001010':
                threshold = 22
            # elif pattern == '1001001010' and target_interval == 80:
            #     threshold = 40
            # elif pattern == '1001001010' and target_interval == 80:
            #     threshold = 25
            # elif pattern == '1001001010' and target_interval == 95:
            #     threshold = 20
            # elif pattern == '1001001010' and target_interval == 100:
            #     threshold = 25

            # filtered_peaks_with_tactus = find_filtered_peaks(y_complex_pred_out, start_sign, threshold=threshold)
            # filtered_peaks_with_tactus = filtered_peaks_with_tactus[
            #     (filtered_peaks_with_tactus > start_sign) & (filtered_peaks_with_tactus <= 12000)]
            # filtered_peaks_with_tactus = filtered_peaks_with_tactus - filtered_peaks_with_tactus[0]
            #
            # filtered_peaks_wo_tactus = find_filtered_peaks(motor_output_wo_tactus, start_sign, threshold=20)
            # filtered_peaks_wo_tactus = filtered_peaks_wo_tactus[
            #     (filtered_peaks_wo_tactus > start_sign) & (filtered_peaks_wo_tactus <= 12000)]
            # filtered_peaks_wo_tactus = filtered_peaks_wo_tactus - filtered_peaks_wo_tactus[0]
            #
            # whole_circle = len(pattern) * target_interval
            #
            # normalized_timings_with_tactus = [t % whole_circle / whole_circle for t in filtered_peaks_with_tactus]
            # angles_with_tactus = [2 * np.pi * t for t in normalized_timings_with_tactus]
            # angles_with_tactus = angles_with_tactus[1:]
            # distances_with_tactus = [filtered_peaks_with_tactus[i] - filtered_peaks_with_tactus[i - 1] for i in range(1, len(filtered_peaks_with_tactus))]
            # # print(np.round(np.diff(filtered_peaks) / target_interval))
            #
            # normalized_timings_wo_tactus = [t % whole_circle / whole_circle for t in filtered_peaks_wo_tactus]
            # angles_wo_tactus = [2 * np.pi * t for t in normalized_timings_wo_tactus]
            # angles_wo_tactus = angles_wo_tactus[1:]
            # distances_wo_tactus = [filtered_peaks_wo_tactus[i] - filtered_peaks_wo_tactus[i - 1] for i in range(1, len(filtered_peaks_wo_tactus))]
            #
            #
            # # Collect phase shift errors for each target_interval (with and without tactus)
            # _, phase_shift_errors_with_tactus = get_flexible_near_elements_and_errors(whole_circle, radius_angles, angles_with_tactus, distances_with_tactus)
            # _, phase_shift_errors_wo_tactus = get_flexible_near_elements_and_errors(whole_circle, radius_angles, angles_wo_tactus, distances_wo_tactus)
            #
            # # Store errors by interval for both sets
            # errors_by_interval_with_tactus[target_interval] = phase_shift_errors_with_tactus
            # errors_by_interval_wo_tactus[target_interval] = phase_shift_errors_wo_tactus

            _, target_timing_lst = calculate_ibis_from_output(test_y)
            _, output_with_tactus_timing_ls = calculate_ibis_from_output(y_complex_pred_out, threshold=70, height_threshold=threshold)
            _, output_wo_tactus_timing_ls = calculate_ibis_from_output(y_complex_pred_out, threshold=70, height_threshold=20)

            # output_with_tactus_timing_ls = filtered_peaks_with_tactus
            # output_wo_tactus_timing_ls = filtered_peaks_wo_tactus

            target_timing_lst = target_timing_lst[(target_timing_lst > start_sign) & (target_timing_lst <= 12000)]
            output_with_tactus_timing_ls = output_with_tactus_timing_ls[(output_with_tactus_timing_ls > start_sign) & (output_with_tactus_timing_ls <= 12000)]
            output_wo_tactus_timing_ls = output_wo_tactus_timing_ls[(output_wo_tactus_timing_ls > start_sign) & (output_wo_tactus_timing_ls <= 12000)]
            print(f'target_interval: {target_interval}')
            # print(len(target_timing_lst))
            # print(len(output_with_tactus_timing_ls))
            # print(len(output_wo_tactus_timing_ls))
            print(f'ratio_with_tactus_pattern{pattern} =', len(target_timing_lst) / len(output_with_tactus_timing_ls))
            print(f'ratio_without_tactus_pattern{pattern} =', len(target_timing_lst) / len(output_wo_tactus_timing_ls))



            errors_by_interval_with_tactus[target_interval] = [calculate_error(target, output_with_tactus_timing_ls) for target in target_timing_lst]
            errors_by_interval_wo_tactus[target_interval] = [calculate_error(target, output_wo_tactus_timing_ls) for target in target_timing_lst]

            # errors_by_interval_with_tactus[target_interval] = [element / (target_interval * 6) for element in phase_shift_errors_with_tactus]
            # errors_by_interval_wo_tactus[target_interval] = [element / (target_interval * 6) for element in phase_shift_errors_wo_tactus]

        # Plot the box plot for this pattern with side-by-side comparisons
        fig, ax = plt.subplots(figsize=(10, 6))

        # Prepare data for plotting (side by side)
        # positions_with_tactus = np.arange(len(interbeat_intervals)) * 2.0  # Offset positions for with tactus
        positions_with_tactus = np.arange(len(interbeat_intervals)) * 1.0  # Offset positions for with tactus
        # positions_wo_tactus = positions_with_tactus + 0.6  # Offset positions for without tactus
        positions_wo_tactus = positions_with_tactus  # Offset positions for without tactus

        intervals_with_tactus = []
        errors_with_tactus = []

        for interval, errors in errors_by_interval_with_tactus.items():
            intervals_with_tactus.extend([int(interval*6)] * len(errors))  # repeat the interval for each error
            errors_with_tactus.extend(errors)  # add each error value

        intervals_wo_tactus = []
        errors_wo_tactus = []

        for interval, errors in errors_by_interval_wo_tactus.items():
            intervals_wo_tactus.extend([int(interval*6)] * len(errors))
            errors_wo_tactus.extend(errors)

        # Prepare the data for 'With Tactus'
        data_with_tactus = pd.DataFrame({
            'Interval': intervals_with_tactus,  # flattened intervals
            'Error': errors_with_tactus,  # flattened error values
            'Group': 'With Tactus'  # label for the group
        })

        # Prepare the data for 'Without Tactus'
        data_wo_tactus = pd.DataFrame({
            'Interval': intervals_wo_tactus,
            'Error': errors_wo_tactus,
            'Group': 'Without Tactus'
        })

        # Combine the two dataframes
        data_combined = pd.concat([data_with_tactus, data_wo_tactus])

        # # Use seaborn's violinplot to plot both sets of data with different colors
        # sns.violinplot(x='Interval', y='Error', hue='Group', data=data_combined, ax=ax,
        #                split=True, palette={'With Tactus': reds[-1], 'Without Tactus': blues[-1]},
        #                showmedians=True)
        # # ax.violinplot(errors_by_interval_with_tactus.values(), positions=positions_with_tactus, showmeans=False,
        # #               showmedians=True, color='lightblue')
        # # ax.violinplot(errors_by_interval_wo_tactus.values(), positions=positions_wo_tactus, showmeans=False,
        # #               showmedians=True, color='lightgreen')
        #
        # # Set labels and title
        # ax.set_xlabel('Target Interbeat Interval (ms)')
        # ax.set_ylabel('Phase Shift Error (ms)')
        # ax.set_title(f'Phase Shift Error Violin Plot for Pattern {pattern} (With and Without Tactus)')
        #
        # # Create a custom legend
        # blue_patch = plt.Line2D([0], [0], color=reds[-1], lw=4, label='With Tactus')
        # green_patch = plt.Line2D([0], [0], color=blues[-1], lw=4, label='Without Tactus')
        # ax.legend(handles=[blue_patch, green_patch])
        #
        # # Set custom x-ticks, assuming interbeat_intervals is the list of intervals
        # # plt.xticks(ticks=sorted(set(positions_with_tactus + positions_wo_tactus)), labels=interbeat_intervals)
        # plt.xticks()
        # if save_fig:
        #     plt.savefig(f'{save_path_figure}/fig_compare_with_wo_tactus_violin_{pattern}_{target_interval}.pdf', dpi=300)
        #
        # # Show the plot
        # plt.show()


        # fig, ax = plt.subplots(figsize=(10, 6))
        # # Prepare data for plotting (side by side)
        # positions_with_tactus = np.arange(len(interbeat_intervals)) * 2.0  # Offset positions for with tactus
        # positions_wo_tactus = positions_with_tactus + 0.6  # Offset positions for without tactus
        #
        # ax.boxplot(errors_by_interval_with_tactus.values(), positions=positions_with_tactus, widths=0.4,
        #            patch_artist=True,
        #            boxprops=dict(facecolor='lightblue'), labels=interbeat_intervals)
        # ax.boxplot(errors_by_interval_wo_tactus.values(), positions=positions_wo_tactus, widths=0.4, patch_artist=True,
        #            boxprops=dict(facecolor='lightgreen'))
        #
        # ax.set_xlabel('Target Interbeat Interval')
        # ax.set_ylabel('Phase Shift Error')
        # ax.set_title(f'Phase Shift Error Violin Plot for Pattern {pattern} (With and Without Tactus)')
        #
        # # Create a custom legend
        # blue_patch = plt.Line2D([0], [0], color='lightblue', lw=4, label='With Tactus')
        # green_patch = plt.Line2D([0], [0], color='lightgreen', lw=4, label='Without Tactus')
        # ax.legend(handles=[blue_patch, green_patch])
        #
        # # Set custom x-ticks, assuming interbeat_intervals is the list of intervals
        # plt.xticks(ticks=sorted(set(positions_with_tactus + positions_wo_tactus)), labels=interbeat_intervals)
        #
        # # Show the plot
        # plt.show()

        # Calculate mean and variance for with tactus
        for key, values in errors_by_interval_with_tactus.items():
            # mean_with_tactus = np.mean(values)
            # variance_with_tactus = np.var(values)

            values = np.array(values)

            # Calculate quartiles and IQR
            q1 = np.percentile(values, 25)
            q3 = np.percentile(values, 75)
            iqr = q3 - q1

            # Define bounds for outlier removal
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            # Filter out the outliers
            filtered_values = values[(values >= lower_bound) & (values <= upper_bound)]

            # Calculate mean and variance without outliers
            mean_with_tactus = np.mean(filtered_values)
            variance_with_tactus = np.std(filtered_values)

            print(
                f'For interbeat interval {key} (with tactus): Mean = {mean_with_tactus}, Variance = {variance_with_tactus}')

        # Calculate mean and variance for without tactus
        for key, values in errors_by_interval_wo_tactus.items():
            # mean_wo_tactus = np.mean(values)
            # variance_wo_tactus = np.var(values)
            # Assuming 'values' is your data array
            # Convert values to a NumPy array if it isn't already
            values = np.array(values)

            # Calculate quartiles and IQR
            q1 = np.percentile(values, 25)
            q3 = np.percentile(values, 75)
            iqr = q3 - q1

            # Define bounds for outlier removal
            lower_bound = q1 - 1.5 * iqr
            upper_bound = q3 + 1.5 * iqr

            # Filter out the outliers
            filtered_values = values[(values >= lower_bound) & (values <= upper_bound)]

            # Calculate mean and variance without outliers
            mean_wo_tactus = np.mean(filtered_values)
            variance_wo_tactus = np.std(filtered_values)
            print(
                f'For interbeat interval {key} (without tactus): Mean = {mean_wo_tactus}, Variance = {variance_wo_tactus}')

        # fig, ax = plt.subplots(figsize=(10, 6))

        # Prepare data for plotting (side by side)
        positions_with_tactus = np.arange(len(interbeat_intervals)) * 2.0  # Offset positions for with tactus
        positions_wo_tactus = positions_with_tactus + 0.6  # Offset positions for without tactus

        # Plot box plots for with and without tactus
        # Plot box plots for with and without tactus without outliers
        ax.boxplot(errors_by_interval_with_tactus.values(), positions=positions_with_tactus, widths=0.4,
                   patch_artist=True, boxprops=dict(facecolor=reds[-1]), labels=scaled_ds_interbeat_intervals,
                   showfliers=False)  # Remove outliers for 'with tactus'

        ax.boxplot(errors_by_interval_wo_tactus.values(), positions=positions_wo_tactus, widths=0.4,
                   patch_artist=True, boxprops=dict(facecolor=blues[-1]),
                   showfliers=False)  # Remove outliers for 'without tactus'

        # ax.boxplot(errors_by_interval_with_tactus.values(), positions=positions_with_tactus, widths=0.4,
        #            patch_artist=True, boxprops=dict(facecolor=reds[-1]), labels=scaled_ds_interbeat_intervals)
        # ax.boxplot(errors_by_interval_wo_tactus.values(), positions=positions_wo_tactus, widths=0.4,
        #            patch_artist=True, boxprops=dict(facecolor=blues[-1]))


        # Set x-axis label and title
        ax.set_xlabel('Basic Inter-beat Interval (ms)')
        ax.set_ylabel('Prediction (ms)')
        ax.set_title(f'Phase Shift Error Box Plot for Pattern {pattern} (With and Without Whole system)')

        # Create a custom legend
        blue_patch = plt.Line2D([0], [0], color=reds[-1], lw=4, label='With Whole System')
        green_patch = plt.Line2D([0], [0], color=blues[-1], lw=4, label='With Single Layer')
        ax.legend(handles=[blue_patch, green_patch])

        # Set custom x-ticks in the middle of each interval group
        middle_positions = positions_with_tactus + 0.3  # Middle point between the two box plots for each interval
        plt.xticks(ticks=middle_positions, labels=scaled_ds_interbeat_intervals)

        # data_combined['Tactus'] = ['With Tactus'] * len(data_with_tactus) + ['Without Tactus'] * len(data_wo_tactus)
        #
        # # Add a column for the interbeat intervals
        # data_combined['Interbeat Interval'] = data_combined['Interbeat Interval'].astype(str)
        #
        # # Create a figure and axis
        # plt.figure(figsize=(10, 6))
        #
        # # Use seaborn's boxplot
        # sns.boxplot(x='Interbeat Interval', y='Error', hue='Tactus', data=data_combined,
        #             palette={'With Tactus': 'red', 'Without Tactus': 'blue'})
        #
        # # Customize labels and title
        # plt.xlabel('Interbeat Interval')
        # plt.ylabel('Phase Shift Error')
        # plt.title('Comparison of Errors With and Without Tactus')
        #
        # # Show the plot
        # plt.show()

        if save_fig:
            plt.savefig(f'{save_path_figure}/fig_compare_with_single_layer_box_{pattern}_{target_interval}.pdf', dpi=300)


        # Show the plot
        plt.show()



###############################################################
## latex table
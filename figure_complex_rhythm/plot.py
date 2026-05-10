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
from matplotlib.ticker import FuncFormatter
import seaborn as sns
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D
from scipy.stats import gaussian_kde
from scipy.interpolate import CubicSpline

# save_path_EEG = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/EEG_spectrum'
save_path_EEG = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/final_patterns_results'
# save_path_figure = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/final_patterns_figures/dot_plots'
save_path_figure = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/final_patterns_figures'
save_path = '/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/final_patterns_results'
save_path_wo_tactus = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/with_fb_wo_tactus'
# save_path = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results'
# os.makedirs(save_path)
# save_path_figure = '/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/figure_2nd_jp'
# save_path_figure = '/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/all_patterns_with_tactus_dots'
save_path_wo_higher = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/wo_higher_level'
save_path_single_layer = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/single_layer'


save_fig = True
# colors = ['#D4B4A1', '#80221E', '#80221E', '#AD7C59', '#B85C48', '#CABCAB']
colors = ['#5CAAD7', '#D35B4D', '#E8B547']

blues = ['#115699', '#0E6DB3', '#5CAAD7', '#95C6DE']
reds = ['#8E0D29', '#BB1E38', '#D35B4D', '#F6BCA9']
yellows = ['#E19D49', '#E8B547', '#EFC99B']
greens = ['#365C3B', '#4A6C4C', '#7DA47C', '#ABD0A7']

plot_output = False
time_diff_error = False
plot_neuron_activity = False
# plot_tatum_distribution = False
plot_tactus_distribution = False
plot_final_output = True
plot_fb_IBI_distribution = False
compare_w_and_wo_tactus = False
metric_calculation = False
tactus_metric_calculation = False


# rhythm_patterns = ['101001', '10101001', '101000', '10010', '1001001010', '1011001010', '101010100100']
rhythm_patterns = ['101001', '10101001', '101000', '10010', '1001001010', '10110010', '101010100100']
# rhythm_patterns = ['101000']

# rhythm_patterns = ['10', '100', '1000']
# scaled_ds_interbeat_intervals = [70 * 6, 75* 6, 80* 6, 85* 6, 90* 6, 95* 6, 100* 6]
# scaled_ds_interbeat_intervals = [35 * 6, 40 * 6, 45 * 6, 50 * 6]
# interbeat_intervals = [70, 75, 80, 85, 90, 95, 100]
# interbeat_intervals = [35, 40, 45, 50]
# scaled_ds_interbeat_intervals = [83 * 6, 50 * 6, 35 * 6]
interbeat_intervals = [83, 50, 35]
# interbeat_intervals = [50]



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

# def find_filtered_peaks(data, start_point, threshold, distance):
#     # Apply threshold after start_point
#     start_point = start_point
#     data_segment = data[start_point:]
#
#     # Detect peaks by finding points where data is above the threshold
#     peaks = np.where(data_segment > threshold)[0]
#
#     # Apply filtering: remove peaks within the next 60 time steps after a detected peak
#     filtered_peaks = []
#     if len(peaks) > 0:
#         last_peak = peaks[0]
#         filtered_peaks.append(last_peak)
#
#         for peak in peaks[1:]:
#             if peak > last_peak + distance:
#                 filtered_peaks.append(peak)
#                 last_peak = peak
#
#
#     # Convert the peak indices back to the original data indices
#     filtered_peaks = [peak + start_point for peak in filtered_peaks]
#
#     return np.array(filtered_peaks)


def find_filtered_peaks(data, start_point, threshold, distance=30, min_distance_between_peaks=70):
    # Initialize list for filtered peaks
    filtered_peaks = []

    # Apply threshold after start_point
    data_segment = data[start_point:]

    # Detect peaks by finding points where data is above the threshold
    peaks = np.where(data_segment > threshold)[0]

    # # Iterate through each detected peak
    # for peak in peaks:
    #     # Ensure peak is the max within the next `distance` time steps
    #     max_found = False
    #     current_peak = peak
    #     while not max_found:
    #         # Define the window of `distance` time steps
    #         end_point = min(current_peak + distance, len(data_segment))
    #         max_value = np.max(data_segment[current_peak:end_point])
    #
    #         # Check if the current peak is the maximum
    #         if data_segment[current_peak] >= max_value:
    #             adjusted_peak = current_peak + start_point
    #
    #             # Ensure the new peak is at least min_distance_between_peaks from the last peak
    #             if len(filtered_peaks) == 0 or (adjusted_peak - filtered_peaks[-1] >= min_distance_between_peaks):
    #                 filtered_peaks.append(adjusted_peak)
    #             max_found = True
    #         else:
    #             # Update current_peak to the new maximum location
    #             current_peak = np.argmax(data_segment[current_peak:end_point]) + current_peak
    # Process peaks in real-time
    last_selected_peak = -min_distance_between_peaks  # Ensure the first peak is considered

    for peak in peaks:
        # Adjust peak index to original data
        peak += start_point

        # Skip peaks that are too close to the last selected peak
        if peak - last_selected_peak >= min_distance_between_peaks:
            # Check if this peak is the local maximum within the specified distance
            start_check = max(0, peak - distance)
            end_check = min(len(data), peak + distance + 1)
            if data[peak] == max(data[start_check:end_check]):
                filtered_peaks.append(peak)
                last_selected_peak = peak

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

def smooth(tensor_data):
    # Convert tensor to numpy array for interpolation
    data_np = tensor_data

    # Define the window size for the moving average
    window_size = 5

    # Apply moving average filter (pad to keep length the same)
    smoothed_data = np.convolve(data_np, np.ones(window_size) / window_size, mode='same')

    # Convert back to a tensor if needed
    smoothed_tensor = torch.tensor(smoothed_data, dtype=torch.float32)

    return smoothed_data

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
            test_y = torch.load(f'{save_path}/target_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(-1).detach().cpu().numpy()
            y_tatum_out = torch.load(f'{save_path}/tatum_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(-1).detach().cpu().numpy()
            y_tactus_out = torch.load(f'{save_path}/tactus_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(-1).detach().cpu().numpy()
            y_complex_pred_out = torch.load(f'{save_path}/final_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(-1).detach().cpu().numpy()
            motor_state = torch.load(f'{save_path}/motor_states({pattern})_{target_interval}.pt')
            start_sign = torch.load(f'{save_path}/tactus_start_pos({pattern})_{target_interval}.pt')

            plt.figure(figsize=(20, 6))
            plt.plot(test_y.data, blues[3], label=f'complex_pattern_reference')
            plt.plot(y_tatum_out.data, reds[2], label=f'tatum_pred')
            plt.legend()
            plt.title(f'tatum_output({pattern})_{target_interval}')
            if save_fig:
                plt.savefig(f'{save_path_figure}/fig_tatum_output({pattern})_{target_interval}.pdf', dpi=300)
            plt.show()

            plt.figure(figsize=(20, 6))
            plt.plot(test_y.data, blues[3], label=f'complex_pattern_reference')
            plt.plot(y_tactus_out, reds[2], label=f'tactus_pred')
            plt.legend()
            plt.title(f'tactus_output({pattern})_{target_interval}')
            if save_fig:
                plt.savefig(f'{save_path_figure}/fig_tactus_output({pattern})_{target_interval}.pdf', dpi=300)
            plt.show()

            a = smooth(y_complex_pred_out)
            plt.figure(figsize=(20, 6))
            plt.plot(test_y.data, blues[3], label=f'complex_pattern_reference')
            plt.plot(y_complex_pred_out.data, reds[2], label=f'motor_pred')
            # plt.plot(a.data, 'b', label=f'motor_pred_smooth')
            # plt.axhline(y=21, color='green', linestyle='--', label='y=20')
            # for i in range(len(filtered_peaks)):
            #     plt.axvline(x=filtered_peaks[i], color='green', linestyle='--')
            print('target', find_peaks(test_y, height=1)[0])
            print('model', find_peaks(y_complex_pred_out, height=1)[0])

            plt.legend()
            plt.title(f'motor_output({pattern})_{target_interval}')
            if save_fig:
                plt.savefig(f'{save_path_figure}/fig_motor_output({pattern})_{target_interval}.pdf', dpi=300)
            plt.show()

'''IBI figures'''
# ### Tatum
# if plot_tatum_distribution:
#     # Initialize a DataFrame to store the errors
#     errors_df = pd.DataFrame(columns=['Pattern', 'Target_IBI', 'Error'])
#
#     # Load the output data, calculate IBIs, and calculate the errors
#     for pattern in rhythm_patterns:
#         for target_interval in interbeat_intervals:
#             # Load the model output from the file
#             y_tatum_out = torch.load(f'{save_path}/tatum_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
#                 -1).detach().cpu().numpy()
#             start_sign = torch.load(f'{save_path}/tactus_start_pos({pattern})_{target_interval}.pt')
#
#
#             # Calculate IBIs from the output
#             _, tatum_timing_lst = calculate_ibis_from_output(y_tatum_out, height_threshold=0)
#
#             tatum_timing_lst = tatum_timing_lst[(tatum_timing_lst > start_sign) & (tatum_timing_lst <= 12000)]
#             actual_ibis = np.diff(tatum_timing_lst)
#
#
#             # Calculate the errors compared to the target interval
#             errors = np.abs(actual_ibis - target_interval) / target_interval
#
#             # Store the errors in the DataFrame
#             for error in errors:
#                 errors_df = errors_df.append({'Pattern': pattern, 'Target_IBI': target_interval, 'Error': error},
#                                              ignore_index=True)
#
#     # Plot the bar chart with error bars for each pattern
#     for pattern in rhythm_patterns:
#         pattern_data = errors_df[errors_df['Pattern'] == pattern]
#
#         # # Prepare the data for plotting
#         # means = pattern_data.groupby('Target_IBI')['Error'].mean().values
#         # std_devs = pattern_data.groupby('Target_IBI')['Error'].std().values
#         ind = np.arange(len(interbeat_intervals))  # x locations for the groups
#         # width = 0.35  # the width of the bars
#
#         # # Create the plot
#         # fig, ax = plt.subplots(figsize=(10, 5))
#         #
#         # # Plot the bars with error bars
#         # bars = ax.bar(ind, means, width, yerr=std_devs, capsize=5, color=blues[-1], label=pattern)
#         #
#         # # Add error bars manually to ensure they are at the center of each bar
#         # for bar, std in zip(bars, std_devs):
#         #     x = bar.get_x() + bar.get_width() / 2
#         #     y = bar.get_height()
#         #     ax.errorbar(x, y, yerr=std, fmt='none', ecolor='black', capsize=5)
#
#         # Calculate IQR and remove outliers from the data
#         def remove_outliers(group):
#             Q1 = group.quantile(0.25)
#             Q3 = group.quantile(0.75)
#             IQR = Q3 - Q1
#             lower_bound = Q1 - 1.5 * IQR
#             upper_bound = Q3 + 1.5 * IQR
#             return group[(group >= lower_bound) & (group <= upper_bound)]
#
#
#         # Apply the function to remove outliers for each Target_IBI group
#         pattern_data_filtered = pattern_data.groupby('Target_IBI').apply(
#             lambda x: remove_outliers(x['Error'])).reset_index(level=0, drop=True)
#
#         # Update pattern_data with the filtered data
#         pattern_data = pattern_data.loc[pattern_data.index.isin(pattern_data_filtered.index)]
#
#         # Create the plot
#         fig, ax = plt.subplots(figsize=(12, 6))
#
#         # Plot the box plot
#         # sns.boxplot(data=pattern_data.groupby('Target_IBI')['Error'].groups, ax=ax, palette='Blues', width=0.6)
#         # sns.boxplot(x='Target_IBI', y='Error', data=pattern_data, palette='colorblind')  # Adjust color palette as needed
#         sns.boxplot(x='Target_IBI', y='Error', data=pattern_data, color=reds[-1])  # Adjust color palette as needed
#
#         # Set the x-axis tick labels to the interbeat intervals
#         scaled_interbeat_intervals = [x * 6 for x in interbeat_intervals]
#         ax.set_xticks(range(len(scaled_interbeat_intervals)))
#         ax.set_xticklabels(scaled_interbeat_intervals)
#
#         # Set plot labels and title
#         ax.set_xlabel('Target Interbeat Interval (ms)')
#         ax.set_ylabel('Mean Absolute Error Ratio')
#         ax.set_title(f'Error Distribution for Pattern: {pattern}')
#         ax.set_xticks(ind)
#         ax.set_xticklabels(scaled_interbeat_intervals)
#         ax.legend()
#
#         if save_fig:
#             plt.savefig(f'{save_path_figure}/fig_tatum_error_ratio_distribution_{pattern}).pdf', dpi=300)
#
#         # Show the plot
#         plt.show()

def remove_outliers(df, column, multiplier=1.5):
    """
    Remove outliers based on the IQR method.
    :param df: Input DataFrame
    :param column: Column to filter outliers
    :param multiplier: Multiplier for the IQR (default is 1.5)
    :return: Filtered DataFrame
    """
    Q1 = df[column].quantile(0.05)  # First quartile
    Q3 = df[column].quantile(0.95)  # Third quartile
    IQR = Q3 - Q1  # Interquartile range
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]


### Tactus
if plot_tactus_distribution:
    # # Initialize a list to collect the data
    # data_list = []
    #
    # # Your provided code to load model outputs and calculate intervals
    # for pattern in rhythm_patterns:
    #     for target_interval in interbeat_intervals:
    #         # Load the model output from the file
    #         y_tactus_out = torch.load(f'{save_path}/tactus_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
    #             -1).detach().cpu().numpy()
    #
    #         # Calculate the inter-beat intervals
    #         interval, _ = calculate_ibis_from_output(y_tactus_out, height_threshold=0)
    #
    #         # Store the data in the list for plotting later
    #         for value in interval / target_interval:
    #             data_list.append([pattern, int(target_interval * 6), value])
    #
    # # Convert the data into a long format DataFrame for seaborn
    # df = pd.DataFrame(data_list, columns=['Pattern', 'Target Interval', 'Interval'])
    #
    # # Plotting violin plots for each pattern
    # for pattern in rhythm_patterns:
    #     plt.figure(figsize=(12, 6))
    #     sns.violinplot(x='Target Interval', y='Interval', data=df[df['Pattern'] == pattern], color=reds[-1])
    #
    #     # Add horizontal lines at y=2 and y=3
    #     plt.axhline(y=2, color=blues[0], linestyle='--', label='y=2')
    #     plt.axhline(y=3, color=blues[1], linestyle='--', label='y=3')
    #     plt.axhline(y=5, color=blues[2], linestyle='--', label='y=5')
    #
    #     plt.title(f'Violin Plot for Pattern {pattern}')
    #     plt.xlabel('Basic Inter-Beat Interval (ms)')
    #     plt.ylabel('Interval Distribution')
    #
    #     # Show the legend for the horizontal lines
    #     plt.legend()
    #
    #     if save_fig:
    #         plt.savefig(f'{save_path_figure}/fig_tactus_IBI_ratio_distribution_{pattern}).pdf', dpi=300)
    #     # Show the plot
    #     plt.show()
    # Initialize a list to collect the data
    # Initialize a list to collect the data
    data_list = []

    # Load model outputs and calculate intervals
    for pattern in rhythm_patterns:
        for target_interval in interbeat_intervals:
            # Load the model output from the file
            y_tactus_out = torch.load(f'{save_path}/tactus_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()

            # Calculate the inter-beat intervals
            interval, _ = calculate_ibis_from_output(y_tactus_out, height_threshold=0)

            # Store the data in the list for plotting later
            for value in interval / target_interval:
                data_list.append([pattern, target_interval, value])

    # Define the mapping of target intervals to BPM labels
    target_interval_to_bpm = {83: '60 BPM', 50: '100 BPM', 35: '140 BPM'}

    # Convert the data into a long format DataFrame for seaborn
    df = pd.DataFrame(data_list, columns=['Pattern', 'Target Interval', 'Interval'])

    # Map 'Target Interval' to BPM labels
    df['Target Interval Label'] = df['Target Interval'].map(target_interval_to_bpm)

    # Remove outliers from the 'Interval' column
    filtered_df = remove_outliers(df, 'Interval')

    # Create a single large figure
    plt.figure(figsize=(16, 8))

    # Create a combined violin plot
    sns.violinplot(
        x='Pattern',
        y='Interval',
        hue='Target Interval Label',  # Use the mapped labels for the legend
        data=filtered_df,
        palette=colors
    )

    # Add horizontal lines at y=2, y=3, and y=5
    plt.axhline(y=2, color=greens[0], linestyle='--', label='y=2')
    plt.axhline(y=3, color=greens[1], linestyle='--', label='y=3')
    plt.axhline(y=4, color=greens[2], linestyle='--', label='y=4')
    plt.axhline(y=5, color=greens[3], linestyle='--', label='y=5')

    # Add labels, title, and legend
    plt.title('Violin Plot for Interval Distribution Across Patterns and Target Intervals')
    plt.xlabel('Rhythm Patterns', fontsize=22)
    plt.ylabel('Interval Ratio', fontsize=22)
    # plt.legend(title='Target Interval')
    plt.xticks(fontsize=18, rotation=20)  # Adjust x-axis tick font size and optional rotation
    plt.yticks(fontsize=18)
    plt.legend()

    # Save the figure if required
    if save_fig:
        plt.savefig(f'{save_path_figure}/violin_plot_tactus_IBI_ratio_distribution.pdf', dpi=300)

    # Show the plot
    plt.show()


    # # Initialize a list to collect the data
    # data_list = []
    #
    # # Load model outputs and calculate intervals
    # for pattern in rhythm_patterns:
    #     for target_interval in interbeat_intervals:
    #         # Load the model output from the file
    #         y_tactus_out = torch.load(f'{save_path}/tactus_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
    #             -1).detach().cpu().numpy()
    #
    #         # Calculate the inter-beat intervals
    #         interval, _ = calculate_ibis_from_output(y_tactus_out, height_threshold=0)
    #
    #         # Store the data in the list for plotting later
    #         for value in interval / target_interval:
    #             data_list.append([pattern, int(target_interval * 6), value])
    #
    # # Convert the data into a DataFrame
    # df = pd.DataFrame(data_list, columns=['Pattern', 'Target Interval', 'Interval'])
    #
    # # Plotting 3D KDE plots for each pattern
    # for pattern in rhythm_patterns:
    #     fig = plt.figure(figsize=(12, 8))
    #     ax = fig.add_subplot(111, projection='3d')
    #
    #     # Extract data for the current pattern
    #     pattern_data = df[df['Pattern'] == pattern]
    #
    #     # Get unique target intervals for x-axis positions
    #     target_intervals = sorted(pattern_data['Target Interval'].unique())
    #
    #     # Loop through each target interval and plot the smoothed distribution
    #     for i, target_interval in enumerate(target_intervals):
    #         interval_data = pattern_data[pattern_data['Target Interval'] == target_interval]['Interval'].values
    #
    #         # Perform KDE
    #         kde = gaussian_kde(interval_data)
    #         x = np.linspace(min(interval_data), max(interval_data), 100)
    #         density = kde(x)
    #
    #         # Create x values as the current target interval, repeated for density length
    #         x_values = np.full_like(density, target_interval)
    #
    #         # Plot the density as a filled surface
    #         ax.plot(x_values, x, density, color=blues[min(i, len(blues) - 1)], alpha=0.6)
    #
    #         # Find the closest point to interval ratio 3
    #         closest_idx = (np.abs(x - 2)).argmin()
    #         ax.scatter(x_values[closest_idx], x[closest_idx], density[closest_idx], color='red', s=50,
    #                    label='Interval Ratio ≈ 2' if i == 0 else "")
    #
    #     # Set labels and title
    #     ax.set_xlabel('Basic Inter-Beat Interval (ms)')
    #     ax.set_ylabel('Interval Ratio')
    #     ax.set_zlabel('Density')
    #     ax.set_title(f'3D Smoothed Distribution Plot for Pattern {pattern}')
    #
    #     # Remove the grid
    #     ax.grid(False)
    #
    #     if save_fig:
    #         plt.savefig(f'{save_path_figure}/fig_tactus_IBI_ratio_3D_smoothed_distribution_{pattern}.pdf', dpi=300)
    #     plt.show()

### Final Ouptut (circle plot)
if plot_final_output:
    # for pattern in rhythm_patterns:
    #     # Create a figure for each rhythm pattern
    #     num_intervals = len(interbeat_intervals)
    #     fig, axs = plt.subplots(1, num_intervals, figsize=(6 * num_intervals, 6), subplot_kw={'projection': 'polar'})
    #     fig.suptitle(f'Pattern: {pattern}', fontsize=16)  # Add a title for the whole figure
    #
    #     for i, target_interval in enumerate(interbeat_intervals):
    #         y_complex_pred_out = torch.load(f'{save_path}/final_output({pattern})_{target_interval}.pt').squeeze(
    #             0).squeeze(-1).detach().cpu().numpy()
    #         y_tactus_out = torch.load(f'{save_path}/tactus_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(-1).detach().cpu().numpy()
    #
    #         start_sign = torch.load(f'{save_path}/tactus_start_pos({pattern})_{target_interval}.pt')
    #         start_sign = start_sign - 30
    #
    #         # motor_output_wo_tactus = torch.load(
    #         #     f'{save_path_wo_tactus}/final_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
    #         #     -1).detach().cpu().numpy()
    #         # motor_output_wo_higher = torch.load(
    #         #     f'{save_path_wo_higher}/final_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
    #         #     -1).detach().cpu().numpy()
    #         # motor_output_single_layer = torch.load(
    #         #     f'{save_path_single_layer}/tatum_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
    #         #     -1).detach().cpu().numpy()
    #
    #         threshold = 35
    #         if pattern == '10010' and target_interval == 95:
    #             threshold = 20
    #         elif pattern == '1001001010':
    #             threshold = 22
    #
    #         filtered_peaks_with_tactus = find_filtered_peaks(y_complex_pred_out, start_sign, threshold=threshold, distance=100)
    #         filtered_peaks_with_tactus = filtered_peaks_with_tactus[
    #             (filtered_peaks_with_tactus > start_sign) & (filtered_peaks_with_tactus <= 12000)]
    #         filtered_peaks_with_tactus = filtered_peaks_with_tactus - filtered_peaks_with_tactus[0]
    #
    #         # filtered_peaks_tactus = find_filtered_peaks(y_tactus_out, start_sign, threshold=0, distance=0)
    #         filtered_peaks_tactus, _ = find_peaks(y_tactus_out)
    #         filtered_peaks_tactus = filtered_peaks_tactus[
    #             (filtered_peaks_tactus > start_sign) & (filtered_peaks_tactus <= 12000)]
    #         filtered_peaks_tactus = filtered_peaks_tactus - filtered_peaks_tactus[0]
    #
    #         # filtered_peaks_wo_tactus = find_filtered_peaks(motor_output_wo_tactus, start_sign, threshold=20)
    #         # filtered_peaks_wo_tactus = filtered_peaks_wo_tactus[
    #         #     (filtered_peaks_wo_tactus > start_sign) & (filtered_peaks_wo_tactus <= 12000)]
    #         # filtered_peaks_wo_tactus = filtered_peaks_wo_tactus - filtered_peaks_wo_tactus[0]
    #         #
    #         # filtered_peaks_wo_higher = find_filtered_peaks(motor_output_wo_higher, start_sign, threshold=20)
    #         # filtered_peaks_wo_higher = filtered_peaks_wo_higher[
    #         #     (filtered_peaks_wo_higher > start_sign) & (filtered_peaks_wo_higher <= 12000)]
    #         # filtered_peaks_wo_higher = filtered_peaks_wo_higher - filtered_peaks_wo_higher[0]
    #         #
    #         # filtered_peaks_single_layer = find_filtered_peaks(motor_output_single_layer, start_sign, threshold=20)
    #         # filtered_peaks_single_layer = filtered_peaks_single_layer[
    #         #     (filtered_peaks_single_layer > start_sign) & (filtered_peaks_single_layer <= 12000)]
    #         # filtered_peaks_single_layer = filtered_peaks_single_layer - filtered_peaks_single_layer[0]
    #
    #         whole_circle = len(pattern) * target_interval
    #
    #         normalized_timings_with_tactus = [t % whole_circle / whole_circle for t in filtered_peaks_with_tactus]
    #         angles_with_tactus = [2 * np.pi * t for t in normalized_timings_with_tactus]
    #         angles_with_tactus = angles_with_tactus[1:]
    #         distances_with_tactus = [(filtered_peaks_with_tactus[i] - filtered_peaks_with_tactus[i - 1]) * 6 for i in
    #                                  range(1, len(filtered_peaks_with_tactus))]
    #
    #         normalized_timings_tactus = [t % whole_circle / whole_circle for t in filtered_peaks_tactus]
    #         angles_tactus = [2 * np.pi * t for t in normalized_timings_tactus]
    #         angles_tactus = angles_tactus[1:]
    #         distances_tactus = [(filtered_peaks_tactus[i] - filtered_peaks_tactus[i - 1]) * 6 for i in
    #                                  range(1, len(filtered_peaks_tactus))]
    #
    #         # normalized_timings_wo_tactus = [t % whole_circle / whole_circle for t in filtered_peaks_wo_tactus]
    #         # angles_wo_tactus = [2 * np.pi * t for t in normalized_timings_wo_tactus]
    #         # angles_wo_tactus = angles_wo_tactus[1:]
    #         # distances_wo_tactus = [(filtered_peaks_wo_tactus[i] - filtered_peaks_wo_tactus[i - 1]) * 6 for i in
    #         #                        range(1, len(filtered_peaks_wo_tactus))]
    #         #
    #         # normalized_timings_wo_higher = [t % whole_circle / whole_circle for t in filtered_peaks_wo_higher]
    #         # angles_wo_higher = [2 * np.pi * t for t in normalized_timings_wo_higher]
    #         # angles_wo_higher = angles_wo_higher[1:]
    #         # distances_wo_higher = [(filtered_peaks_wo_higher[i] - filtered_peaks_wo_higher[i - 1]) * 6 for i in
    #         #                        range(1, len(filtered_peaks_wo_higher))]
    #         #
    #         # normalized_timings_single_layer = [t % whole_circle / whole_circle for t in filtered_peaks_single_layer]
    #         # angles_single_layer = [2 * np.pi * t for t in normalized_timings_single_layer]
    #         # angles_single_layer = angles_single_layer[1:]
    #         # distances_single_layer = [(filtered_peaks_single_layer[i] - filtered_peaks_single_layer[i - 1]) * 6 for i in
    #         #                        range(1, len(filtered_peaks_single_layer))]
    #
    #         # Plot each peak as a point on the circle in the corresponding subplot
    #         ax = axs[i]  # Select the i-th subplot for the current interval
    #
    #         lines1, = ax.plot(angles_with_tactus, distances_with_tactus, 'o', label='Proposed Model',
    #                           markerfacecolor='None', markeredgecolor=reds[0], alpha=1)
    #         lines2, = ax.plot(angles_tactus, distances_tactus, 'o', label='Tactus',
    #                           markerfacecolor='None', markeredgecolor=blues[0], alpha=0.8)
    #         # lines2, = ax.plot(angles_single_layer, distances_single_layer, 'o', label='With Single Layer',
    #         #                   markerfacecolor='None', markeredgecolor=blues[0], alpha=0.8)
    #         # lines3, = ax.plot(angles_wo_tactus, distances_wo_tactus, 'o', label='Without Tactus',
    #         #                   markerfacecolor='None', markeredgecolor=yellows[0], alpha=0.6)
    #         # lines4, = ax.plot(angles_wo_higher, distances_wo_higher, 'o', label='Without Higher Cognition',
    #         #                   markerfacecolor='None', markeredgecolor=greens[0], alpha=0.4)
    #         # ax.legend()
    #
    #
    #         # Customize the angle labels to show radians
    #         ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2])
    #         ax.set_xticklabels(['0', r'$\frac{\pi}{2}$', r'$\pi$', r'$\frac{3\pi}{2}$'], color='black',
    #                            fontdict={'size': 12})
    #         ax.set_rlim(0, 4000)
    #
    #         # Add title to each subplot
    #         ax.set_title(f'Pattern:{pattern} IBI:{int(target_interval * 6)}ms', va='bottom')
    #
    #         # Find the positions of all '1's in the pattern
    #         positions = [i for i, char in enumerate(pattern) if char == '1']
    #
    #         # Calculate the angle corresponding to each position
    #         radius_angles = [pos / len(pattern) * 2 * np.pi for pos in positions]
    #
    #         # Plot vertical lines for each '1' in the pattern
    #         for radius_angle in radius_angles:
    #             ax.plot([radius_angle, radius_angle], [0, 4000], color='#01844F', linestyle='--', linewidth=1.5)
    #
    #         # Find the positions of all '0's in the pattern
    #         positions = [i for i, char in enumerate(pattern) if char == '0']
    #
    #         # Calculate the angle corresponding to each position
    #         radius_angles = [pos / len(pattern) * 2 * np.pi for pos in positions]
    #
    #         # Plot vertical lines for each '1' in the pattern
    #         for radius_angle in radius_angles:
    #             ax.plot([radius_angle, radius_angle], [0, 4000], color='#01844F', linestyle=':', linewidth=1.5,
    #                     alpha=0.5)
    #     # fig.legend().texts = fig.legend().texts[0:3]
    #     handles, labels = ax.get_legend_handles_labels()
    #     handles_subset = handles[:4]
    #     labels_subset = labels[:4]
    #
    #     fig.legend(handles_subset, labels_subset)
    #
    #
    #     # Save each figure for the current pattern
    #     if save_fig:
    #         plt.savefig(f'{save_path_figure}/fig_motor_output_dot_{pattern}.pdf', dpi=300)
    #
    #     plt.show()

    '''Draw one BPM each time (Final version used in npj paper)'''
    # Define the grid size for patterns
    num_cols = len(rhythm_patterns)

    # Loop through each target interval
    for target_interval in interbeat_intervals:
        fig, axes = plt.subplots(1, num_cols, subplot_kw={'projection': 'polar'}, figsize=(num_cols * 8, 9))
        # fig.suptitle(f'Target Interval: {int(target_interval * 6)}ms', fontsize=20)
        # fig = plt.figure(figsize=(12, 8))
        # Loop through each pattern
        for col, pattern in enumerate(rhythm_patterns):
            ax = axes[col]  # Access each subplot

            x_lim = 2000

            y_complex_pred_out = torch.load(f'{save_path}/final_output({pattern})_{target_interval}.pt').squeeze(
                0).squeeze(-1).detach().cpu().numpy()
            y_tactus_out = torch.load(f'{save_path}/tactus_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()
            y_tatum_out = torch.load(f'{save_path}/tatum_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()

            start_sign = torch.load(f'{save_path}/tactus_start_pos({pattern})_{target_interval}.pt')
            start_sign = start_sign - 30

            threshold = 5
            if pattern == '101010100100':
                threshold = 10
            elif pattern == '1011001010' and target_interval == 83:
                threshold = 8
            elif pattern == '10010' and target_interval == 83:
                threshold = 10

            y_complex_pred_out = smooth(y_complex_pred_out)
            filtered_peaks_with_tactus = find_filtered_peaks(y_complex_pred_out, start_sign, threshold=threshold,
                                                             distance=30, min_distance_between_peaks=30)
            repeat_start = filtered_peaks_with_tactus[0]
            filtered_peaks_with_tactus = filtered_peaks_with_tactus - filtered_peaks_with_tactus[0]

            y_tactus_out = smooth(y_tactus_out)
            filtered_peaks_tactus = find_filtered_peaks(y_tactus_out, start_sign, threshold=0,
                                                        distance=30, min_distance_between_peaks=30)
            filtered_peaks_tactus = filtered_peaks_tactus[
                (filtered_peaks_tactus > start_sign) & (filtered_peaks_tactus <= 12000)]
            filtered_peaks_tactus = filtered_peaks_tactus - filtered_peaks_tactus[0]

            whole_circle = len(pattern) * target_interval

            normalized_timings_with_tactus = [t % whole_circle / whole_circle for t in filtered_peaks_with_tactus]
            angles_with_tactus = [2 * np.pi * t for t in normalized_timings_with_tactus]
            angles_with_tactus = angles_with_tactus[1:]
            distances_with_tactus = np.diff(filtered_peaks_with_tactus) * 6

            normalized_timings_tactus = [t % whole_circle / whole_circle for t in filtered_peaks_tactus]
            angles_tactus = [2 * np.pi * t for t in normalized_timings_tactus]
            angles_tactus = angles_tactus[1:]
            distances_tactus = [(filtered_peaks_tactus[i] - filtered_peaks_tactus[i - 1]) * 6 for i in
                                range(1, len(filtered_peaks_tactus))]

            ax.plot(angles_with_tactus, distances_with_tactus, 'o', label='Proposed Model',
                    markerfacecolor='None', markeredgecolor=reds[0], alpha=1)
            ax.plot(angles_tactus, distances_tactus, 'o', label='Tactus',
                    markerfacecolor='None', markeredgecolor=blues[0], alpha=0.8)

            ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2])
            ax.set_xticklabels(['0', r'$\frac{\pi}{2}$', r'$\pi$', r'$\frac{3\pi}{2}$'], color='black',
                               fontdict={'size': 12})
            ax.set_rlim(0, x_lim)

            positions = [i for i, char in enumerate(pattern) if char == '1']
            radius_angles = [pos / len(pattern) * 2 * np.pi for pos in positions]
            for radius_angle in radius_angles:
                ax.plot([radius_angle, radius_angle], [0, x_lim], color='#01844F', linestyle='--', linewidth=1.5)

            positions = [i for i, char in enumerate(pattern) if char == '0']
            radius_angles = [pos / len(pattern) * 2 * np.pi for pos in positions]
            for radius_angle in radius_angles:
                ax.plot([radius_angle, radius_angle], [0, x_lim], color='#01844F', linestyle=':', linewidth=1.5,
                        alpha=0.5)

            ax.set_title(f'Pattern: {pattern}', fontsize=14)

        # Adjust layout and add legend
        fig.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for the suptitle
        handles, labels = ax.get_legend_handles_labels()
        fig.legend(handles[:2], labels[:2], loc='upper right', fontsize=12)

        # Save or show the figure
        if save_fig:
            plt.savefig(f'{save_path_figure}/fig_target_interval_{target_interval}.pdf', dpi=300)
        plt.show()

    '''Draw one plot each time'''
    # for pattern in rhythm_patterns:
    #     for i, target_interval in enumerate(interbeat_intervals):
    #         fig = plt.figure(figsize=(6, 6))
    #
    #         x_lim = 2000
    #
    #         ax = plt.subplot(projection='polar')
    #         # fig.suptitle(f'Pattern: {pattern} IBI:{int(target_interval * 6)}ms', fontsize=16)
    #
    #         y_complex_pred_out = torch.load(f'{save_path}/final_output({pattern})_{target_interval}.pt').squeeze(
    #             0).squeeze(-1).detach().cpu().numpy()
    #         y_tactus_out = torch.load(f'{save_path}/tactus_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
    #             -1).detach().cpu().numpy()
    #         y_tatum_out = torch.load(f'{save_path}/tatum_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(-1).detach().cpu().numpy()
    #
    #
    #         start_sign = torch.load(f'{save_path}/tactus_start_pos({pattern})_{target_interval}.pt')
    #         start_sign = start_sign - 30
    #
    #         threshold = 5
    #         if pattern == '101010100100':
    #             threshold = 10
    #         elif pattern == '1011001010' and target_interval == 83:
    #             threshold = 8
    #         elif pattern == '10010' and target_interval == 83:
    #             threshold = 10
    #         # elif pattern == '1011001010' and target_interval == 50:
    #         #     threshold = 0
    #         # elif pattern == '101000':
    #         #     threshold = 10
    #         # elif pattern == '10010':
    #         #     threshold = 10
    #         # elif pattern == '1001001010':
    #         #     threshold = 5
    #
    #
    #         y_complex_pred_out = smooth(y_complex_pred_out)
    #         filtered_peaks_with_tactus = find_filtered_peaks(y_complex_pred_out, start_sign, threshold=threshold,
    #                                                          distance=30, min_distance_between_peaks=30)
    #                                                          # distance=100)
    #         # filtered_peaks_with_tactus = filtered_peaks_with_tactus[
    #         #     (filtered_peaks_with_tactus > start_sign) & (filtered_peaks_with_tactus <= 12000)]
    #         repeat_start = filtered_peaks_with_tactus[0]
    #         filtered_peaks_with_tactus = filtered_peaks_with_tactus - filtered_peaks_with_tactus[0]
    #
    #
    #         y_tactus_out = smooth(y_tactus_out)
    #         filtered_peaks_tactus = find_filtered_peaks(y_tactus_out, start_sign, threshold=0,
    #                                                          distance=30, min_distance_between_peaks=30)
    #         # filtered_peaks_tactus, _ = find_peaks(y_tactus_out, height=0)
    #         filtered_peaks_tactus = filtered_peaks_tactus[
    #             (filtered_peaks_tactus > start_sign) & (filtered_peaks_tactus <= 12000)]
    #         filtered_peaks_tactus = filtered_peaks_tactus - filtered_peaks_tactus[0]
    #
    #         whole_circle = len(pattern) * target_interval
    #
    #         normalized_timings_with_tactus = [t % whole_circle / whole_circle for t in filtered_peaks_with_tactus]
    #         angles_with_tactus = [2 * np.pi * t for t in normalized_timings_with_tactus]
    #         angles_with_tactus = angles_with_tactus[1:]
    #         # distances_with_tactus = [(filtered_peaks_with_tactus[i] - filtered_peaks_with_tactus[i - 1]) * 6 for i in
    #         #                          range(1, len(filtered_peaks_with_tactus))]
    #         distances_with_tactus = np.diff(filtered_peaks_with_tactus) * 6
    #
    #         normalized_timings_tactus = [t % whole_circle / whole_circle for t in filtered_peaks_tactus]
    #         angles_tactus = [2 * np.pi * t for t in normalized_timings_tactus]
    #         angles_tactus = angles_tactus[1:]
    #         distances_tactus = [(filtered_peaks_tactus[i] - filtered_peaks_tactus[i - 1]) * 6 for i in
    #                             range(1, len(filtered_peaks_tactus))]
    #
    #         ax = plt.subplot(projection='polar')
    #
    #         lines1, = ax.plot(angles_with_tactus, distances_with_tactus, 'o', label='Proposed Model',
    #                           markerfacecolor='None', markeredgecolor=reds[0], alpha=1)
    #         lines2, = ax.plot(angles_tactus, distances_tactus, 'o', label='Tactus',
    #                           markerfacecolor='None', markeredgecolor=blues[0], alpha=0.8)
    #
    #         ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2])
    #         ax.set_xticklabels(['0', r'$\frac{\pi}{2}$', r'$\pi$', r'$\frac{3\pi}{2}$'], color='black',
    #                            fontdict={'size': 12})
    #         ax.set_rlim(0, x_lim)
    #
    #         positions = [i for i, char in enumerate(pattern) if char == '1']
    #         radius_angles = [pos / len(pattern) * 2 * np.pi for pos in positions]
    #
    #         for radius_angle in radius_angles:
    #             ax.plot([radius_angle, radius_angle], [0, x_lim], color='#01844F', linestyle='--', linewidth=1.5)
    #
    #         positions = [i for i, char in enumerate(pattern) if char == '0']
    #         radius_angles = [pos / len(pattern) * 2 * np.pi for pos in positions]
    #
    #         for radius_angle in radius_angles:
    #             ax.plot([radius_angle, radius_angle], [0, x_lim], color='#01844F', linestyle=':', linewidth=1.5,
    #                     alpha=0.5)
    #
    #         handles, labels = ax.get_legend_handles_labels()
    #         handles_subset = handles[:2]
    #         labels_subset = labels[:2]
    #
    #         fig.legend(handles_subset, labels_subset)
    #
    #         if save_fig:
    #             plt.savefig(f'{save_path_figure}/fig_motor_output_dot_{pattern}_interval_{target_interval}.pdf',
    #                         dpi=300)
    #
    #         plt.show()



    # for pattern in rhythm_patterns:
    #     # print(pattern)
    #     for target_interval in interbeat_intervals:
    #         # print(target_interval)
    #         y_complex_pred_out = torch.load(f'{save_path}/final_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
    #             -1).detach().cpu().numpy()
    #         start_sign = torch.load(f'{save_path}/tactus_start_pos({pattern})_{target_interval}.pt')
    #
    #         motor_output_wo_tactus = torch.load(f'{save_path_wo_tactus}/final_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
    #             -1).detach().cpu().numpy()
    #
    #
    #         threshold = 35
    #         if pattern == '10010' and target_interval == 95:
    #             threshold = 20
    #         elif pattern == '1001001010':
    #             threshold = 22
    #         # elif pattern == '1001001010' and target_interval == 80:
    #         #     threshold = 40
    #         # elif pattern == '1001001010' and target_interval == 80:
    #         #     threshold = 25
    #         # elif pattern == '1001001010' and target_interval == 95:
    #         #     threshold = 20
    #         # elif pattern == '1001001010' and target_interval == 100:
    #         #     threshold = 25
    #
    #         filtered_peaks_with_tactus = find_filtered_peaks(y_complex_pred_out, start_sign, threshold=threshold)
    #         filtered_peaks_with_tactus = filtered_peaks_with_tactus[(filtered_peaks_with_tactus > start_sign) & (filtered_peaks_with_tactus <= 12000)]
    #         filtered_peaks_with_tactus = filtered_peaks_with_tactus - filtered_peaks_with_tactus[0]
    #
    #         filtered_peaks_wo_tactus = find_filtered_peaks(motor_output_wo_tactus, start_sign, threshold=20)
    #         filtered_peaks_wo_tactus = filtered_peaks_wo_tactus[(filtered_peaks_wo_tactus > start_sign) & (filtered_peaks_wo_tactus <= 12000)]
    #         filtered_peaks_wo_tactus = filtered_peaks_wo_tactus - filtered_peaks_wo_tactus[0]
    #
    #         whole_circle = len(pattern) * target_interval
    #
    #         normalized_timings_with_tactus = [t % whole_circle / whole_circle for t in filtered_peaks_with_tactus]
    #         angles_with_tactus = [2 * np.pi * t for t in normalized_timings_with_tactus]
    #         angles_with_tactus = angles_with_tactus[1:]
    #         distances_with_tactus = [filtered_peaks_with_tactus[i] - filtered_peaks_with_tactus[i - 1] for i in range(1, len(filtered_peaks_with_tactus))]
    #         # print(np.round(np.diff(filtered_peaks) / target_interval))
    #
    #         normalized_timings_wo_tactus = [t % whole_circle / whole_circle for t in filtered_peaks_wo_tactus]
    #         angles_wo_tactus = [2 * np.pi * t for t in normalized_timings_wo_tactus]
    #         angles_wo_tactus = angles_wo_tactus[1:]
    #         distances_wo_tactus = [filtered_peaks_wo_tactus[i] - filtered_peaks_wo_tactus[i - 1] for i in range(1, len(filtered_peaks_wo_tactus))]
    #
    #
    #         # Create a polar plot
    #         plt.figure(figsize=(6, 6))
    #         ax = plt.subplot(111, projection='polar')
    #
    #         # Plot each peak as a point on the circle
    #         lines1, = ax.plot(angles_with_tactus, distances_with_tactus, 'o', label='label', markerfacecolor='None', markeredgecolor=reds[0], alpha=1)
    #         lines2, = ax.plot(angles_wo_tactus, distances_wo_tactus, 'o', label='label', markerfacecolor='None', markeredgecolor=blues[0], alpha=1)
    #
    #         # Customize the angle labels to show radians
    #         ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2])
    #         ax.set_xticklabels(['0', r'$\frac{\pi}{2}$', r'$\pi$', r'$\frac{3\pi}{2}$'],
    #                            color='black', fontdict={'size': 12})
    #         ax.set_rlim(0, 500)
    #
    #         # Add title to the polar plot
    #         ax.set_title(f'{pattern}_{int(target_interval * 6)}', va='bottom')
    #
    #         # Find the positions of all '1's in the pattern
    #         positions = [i for i, char in enumerate(pattern) if char == '1']
    #
    #         # Calculate the angle corresponding to each position
    #         radius_angles = [pos / len(pattern) * 2 * np.pi for pos in positions]
    #
    #         # radius_angle = 2 * np.pi / 3
    #         for radius_angle in radius_angles:
    #             # ax.plot([radius_angle, radius_angle], [0, max(distances_with_tactus)], color='blue', linestyle='-', linewidth=2)
    #             ax.plot([radius_angle, radius_angle], [0, 500], color='blue', linestyle='-', linewidth=2)
    #
    #         if save_fig:
    #             plt.savefig(f'{save_path_figure}/fig_motor_output_dot_{pattern}_{int(target_interval * 6)}.pdf', dpi=300)
    #
    #         plt.show()
            # exit()

            ### compare the phase shift for all the

def compute_phase_difference(tap_onsets, beat_onsets):
    """
    Compute the phase difference between participant taps and metronome beats.

    Parameters:
    - tap_onsets: List of participant tap onsets (Tn).
    - beat_onsets: List of metronome beat onsets (Bn). Must be sorted in ascending order.

    Returns:
    - List of phase differences (ϕ) in degrees for each tap.
    """
    phase_differences = []

    for index, Bn in enumerate(beat_onsets):
        # Find the closest metronome beat onset
        closest_beat_index = min(range(len(tap_onsets)), key=lambda i: abs(tap_onsets[i] - Bn))
        Tn = tap_onsets[closest_beat_index]

        # Determine the next beat onset
        if index + 1 < len(beat_onsets):  # Corrected condition to avoid out-of-range errors
            Bn_next = beat_onsets[index + 1]
        else:
            # If there's no next beat, skip this tap as it can't be computed
            continue

        # Compute the phase difference
        phi = 360 * (Tn - Bn) / (Bn_next - Bn)

        # Append the result
        phase_differences.append(phi)

    return phase_differences

# # Example usage:
# tap_onsets = [0.5, 1.2, 1.9]  # Example participant tap onsets
# beat_onsets = [0.0, 1.0, 2.0, 3.0]  # Example metronome beat onsets
# phase_differences = compute_phase_difference(tap_onsets, beat_onsets)
# print("Phase differences:", phase_differences)

def compute_synchronization_strength(tap_onsets, beat_onsets):
    """
    Compute the synchronization strength R based on the phase differences.

    Parameters:
    - tap_onsets: List of participant tap onsets (Tn).
    - beat_onsets: List of metronome beat onsets (Bn).

    Returns:
    - Synchronization strength R.
    """
    # Calculate phase differences
    phase_differences = compute_phase_difference(tap_onsets, beat_onsets)

    # Convert phase differences from degrees to radians
    phase_differences_rad = np.deg2rad(phase_differences)

    # Compute the complex exponential terms e^(iϕ)
    complex_exponentials = np.exp(1j * phase_differences_rad)

    # Compute the mean of the complex exponentials
    R = np.abs(np.mean(complex_exponentials))

    return R, phase_differences


# # Example usage:
# tap_onsets = [0.5, 1.2, 1.9]  # Example participant tap onsets
# beat_onsets = [0.0, 1.0, 2.0, 3.0]  # Example metronome beat onsets
#
# R, phase_differences = compute_synchronization_strength(tap_onsets, beat_onsets)
#
# print("Phase differences:", phase_differences)
# print("Synchronization strength R:", R)

def compute_mean_asynchrony(tap_onsets, beat_onsets):
    """
    Compute the mean asynchrony between participant taps and metronome beats.

    Parameters:
    - tap_onsets: List of participant tap onsets (Tn).
    - beat_onsets: List of metronome beat onsets (Bn). Must be sorted in ascending order.

    Returns:
    - Mean asynchrony value.
    """
    asynchronies = []

    for index, Bn in enumerate(beat_onsets):
        # Find the closest metronome beat onset
        closest_beat_index = min(range(len(tap_onsets)), key=lambda i: abs(tap_onsets[i] - Bn))
        Tn = tap_onsets[closest_beat_index]


        # Compute the asynchrony (Tn - Bn)
        asynchrony = Tn - Bn
        asynchronies.append(asynchrony)

    # Compute the mean asynchrony
    mean_asynchrony = sum(asynchronies) / len(asynchronies) if asynchronies else None

    return mean_asynchrony * 6

# # Example usage:
# tap_onsets = [0.5, 1.2, 1.9]  # Example participant tap onsets
# beat_onsets = [0.0, 1.0, 2.0, 3.0]  # Example metronome beat onsets
#
# mean_asynchrony = compute_mean_asynchrony(tap_onsets, beat_onsets)
#
# print("Mean asynchrony:", mean_asynchrony)

'''def compute_inter_beat_deviation(tap_onsets, beat_onsets):
    """
    Compute the Inter-beat Deviation (IDB) based on tap and beat onsets.

    Parameters:
    - tap_onsets: List of participant tap onsets (Tn).
    - beat_onsets: List of metronome beat onsets (Bn). Must be sorted in ascending order.

    Returns:
    - Inter-beat Deviation (IDB) value.
    """
    if len(beat_onsets) < 2:
        raise ValueError("beat_onsets must have at least two elements.")

    matched_taps = []

    # Match each Bn with the closest Tn
    for Bn in beat_onsets:
        # Find the closest Tn
        closest_tap_index = min(range(len(tap_onsets)), key=lambda i: abs(tap_onsets[i] - Bn))
        matched_taps.append(tap_onsets[closest_tap_index])

    deviations = []

    # Compute IDB for each valid n >= 2
    for n in range(1, len(beat_onsets)):
        Bn = beat_onsets[n]
        Bn_1 = beat_onsets[n - 1]
        Tn = matched_taps[n]
        Tn_1 = matched_taps[n - 1]

        # Compute the deviation
        numerator = (Bn - Bn_1) - (Tn - Tn_1)
        denominator = Bn - Bn_1
        deviation = numerator / denominator
        deviations.append(deviation)

    # Compute the mean deviation
    IDB = sum(deviations) / len(deviations)

    return IDB'''


def compute_inter_beat_deviation(tap_onsets, beat_onsets):
    """
    Compute the Inter-beat Deviation (IDB) based on tap and beat onsets.

    Parameters:
    - tap_onsets: List of participant tap onsets (Tn).
    - beat_onsets: List of metronome beat onsets (Bn). Must be sorted in ascending order.

    Returns:
    - Inter-beat Deviation (IDB) value.
    """
    if len(beat_onsets) < 2:
        raise ValueError("beat_onsets must have at least two elements.")

    matched_indices = []

    # Match each Bn with the closest Tn and store the index
    for Bn in beat_onsets:
        # Find the index of the closest Tn
        closest_tap_index = min(range(len(tap_onsets)), key=lambda i: abs(tap_onsets[i] - Bn))
        matched_indices.append(closest_tap_index)

    deviations = []

    # Compute IDB for each valid n >= 2
    for n in range(1, len(beat_onsets)):
        Bn = beat_onsets[n]
        Bn_1 = beat_onsets[n - 1]

        # Use the indices to access the real tap_onsets
        Tn = tap_onsets[matched_indices[n]]
        Tn_1 = tap_onsets[matched_indices[n]-1]

        # Compute the deviation
        numerator = abs((Bn - Bn_1) - (Tn - Tn_1))
        denominator = Bn - Bn_1
        deviation = numerator / denominator
        deviations.append(deviation)

    # Compute the mean deviation
    IDB = sum(deviations) / len(deviations)

    return IDB

# # Example usage:
# tap_onsets = [0.5, 1.2, 1.9, 2.8, 3.5]  # Example participant tap onsets
# beat_onsets = [0.0, 1.0, 2.0, 3.0]  # Example metronome beat onsets
#
# IDB = compute_inter_beat_deviation(tap_onsets, beat_onsets)
#
# print("Inter-beat Deviation (IDB):", IDB)

if metric_calculation:
    for pattern in rhythm_patterns:
        for i, target_interval in enumerate(interbeat_intervals):
            fig = plt.figure(figsize=(6, 6))
            ax = plt.subplot(projection='polar')
            # fig.suptitle(f'Pattern: {pattern} IBI:{int(target_interval * 6)}ms', fontsize=16)
            test_y = torch.load(f'{save_path}/target_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()
            y_complex_pred_out = torch.load(f'{save_path}/final_output({pattern})_{target_interval}.pt').squeeze(
                0).squeeze(-1).detach().cpu().numpy()
            y_tactus_out = torch.load(f'{save_path}/tactus_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()
            y_tatum_out = torch.load(f'{save_path}/tatum_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(-1).detach().cpu().numpy()


            start_sign = torch.load(f'{save_path}/tactus_start_pos({pattern})_{target_interval}.pt')
            start_sign = start_sign - 30

            threshold = 5
            if pattern == '101010100100':
                threshold = 10
            # elif pattern == '1011001010' and target_interval == 83:
            #     threshold = 5

            filtered_peaks_test_y = find_filtered_peaks(test_y, start_sign, threshold=threshold,
                                                             distance=30, min_distance_between_peaks=30)

            y_complex_pred_out = smooth(y_complex_pred_out)
            filtered_peaks_with_tactus = find_filtered_peaks(y_complex_pred_out, start_sign, threshold=threshold,
                                                             distance=30, min_distance_between_peaks=30)
                                                             # distance=100)
            # filtered_peaks_with_tactus = filtered_peaks_with_tactus[
            #     (filtered_peaks_with_tactus > start_sign) & (filtered_peaks_with_tactus <= 12000)]
            # repeat_start = filtered_peaks_with_tactus[0]
            filtered_peaks_test_y = filtered_peaks_test_y - filtered_peaks_test_y[0]
            filtered_peaks_with_tactus = filtered_peaks_with_tactus - filtered_peaks_with_tactus[0]

            phase_differences = compute_phase_difference(tap_onsets=filtered_peaks_with_tactus, beat_onsets=filtered_peaks_test_y)
            print(f"Pattern: {pattern}")
            interval_to_bpm = {83: 60, 50: 100, 35: 140}
            bpm = interval_to_bpm.get(target_interval, "Unknown")  # Default to 'Unknown' if no match

            # print(f"Target Interval: {target_interval}, BPM: {bpm}")
            print(f"BPM: {bpm}")

            synchronization_strength, _ = compute_synchronization_strength(
                tap_onsets=filtered_peaks_with_tactus,
                beat_onsets=filtered_peaks_test_y
            )
            print(f"Synchronization Strength: {synchronization_strength:.4f}")

            mean_asynchrony = compute_mean_asynchrony(
                tap_onsets=filtered_peaks_with_tactus,
                beat_onsets=filtered_peaks_test_y
            )
            print(f"Mean Asynchrony: {mean_asynchrony:.4f}")

            IDB = compute_inter_beat_deviation(
                tap_onsets=filtered_peaks_with_tactus,
                beat_onsets=filtered_peaks_test_y
            )
            print(f"Inter-Beat Deviation (IDB): {IDB:.4f}")

def generate_rhythm(time_length, start_time, rhythm_pattern, time_interval):
    # Initialize the output tensor with zeros for both dimensions
    output = torch.zeros((time_length, 1), dtype=torch.float)

    # Prepare the rhythm pattern as a tensor
    pattern_length = len(rhythm_pattern)
    rhythm_pattern_tensor = torch.tensor([int(i) for i in rhythm_pattern])

    # Fill the first dimension based on rhythm pattern and rules
    num_peaks = 0
    for i in range(start_time, time_length, time_interval):
        if rhythm_pattern_tensor[num_peaks % pattern_length] == 1:
            output[i, 0] = 80
        elif rhythm_pattern_tensor[num_peaks % pattern_length] == 0:
            output[i, 0] = -80
        num_peaks += 1

    return output

def widen_pulse(tensor, pulse_value=80, widen_steps=30):
    batch_size, seq_len, n_features = tensor.size()
    widened_tensor = torch.zeros_like(tensor)

    for batch in range(batch_size):
        for feature in range(n_features):
            for time_step in range(seq_len):
                if tensor[batch, time_step, feature] == pulse_value:
                    start_widen = max(0, time_step - widen_steps)
                    end_widen = min(seq_len, time_step + widen_steps + 1)
                    # widened_tensor[batch, start_widen:end_widen, feature] = pulse_value
                    x = torch.linspace(0, 2 * torch.pi, end_widen-start_widen)
                    widened_tensor[batch, start_widen:end_widen, feature] = 80 * torch.sin(0.5 * x)

    return widened_tensor

if tactus_metric_calculation:
    for pattern in rhythm_patterns:
        for i, target_interval in enumerate(interbeat_intervals):
            fig = plt.figure(figsize=(6, 6))
            ax = plt.subplot(projection='polar')
            # fig.suptitle(f'Pattern: {pattern} IBI:{int(target_interval * 6)}ms', fontsize=16)
            test_y = torch.load(f'{save_path}/target_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()
            y_complex_pred_out = torch.load(f'{save_path}/final_output({pattern})_{target_interval}.pt').squeeze(
                0).squeeze(-1).detach().cpu().numpy()
            y_tactus_out = torch.load(f'{save_path}/tactus_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()
            y_tatum_out = torch.load(f'{save_path}/tatum_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(-1).detach().cpu().numpy()


            start_sign = torch.load(f'{save_path}/tactus_start_pos({pattern})_{target_interval}.pt')
            start_sign = start_sign - 30

            threshold = 0
            # if pattern == '101010100100':
            #     threshold = 10


            time_length = 12000
            start_time = 100
            new_pattern = '10'
            test_y_tactus = generate_rhythm(time_length=time_length, start_time=start_time - 33,
                                            rhythm_pattern=new_pattern,
                                            time_interval=target_interval)
            test_y_tactus = widen_pulse(test_y_tactus.unsqueeze(0), widen_steps=30)
            filtered_peaks_test_y = find_filtered_peaks(test_y_tactus.squeeze().numpy(), start_sign, threshold=threshold,
                                                             distance=30, min_distance_between_peaks=30)

            y_tactus_out = smooth(y_tactus_out)
            filtered_peaks_with_tactus = find_filtered_peaks(y_tactus_out, start_sign, threshold=threshold,
                                                             distance=30, min_distance_between_peaks=30)


            # filtered_peaks_with_tactus = filtered_peaks_with_tactus[
            #     (filtered_peaks_with_tactus > start_sign) & (filtered_peaks_with_tactus <= 12000)]
            # repeat_start = filtered_peaks_with_tactus[0]
            filtered_peaks_test_y = filtered_peaks_test_y - filtered_peaks_test_y[0]
            filtered_peaks_with_tactus = filtered_peaks_with_tactus - filtered_peaks_with_tactus[0]

            phase_differences = compute_phase_difference(tap_onsets=filtered_peaks_with_tactus, beat_onsets=filtered_peaks_test_y)
            print(f"Pattern: {pattern}")
            interval_to_bpm = {83: 60, 50: 100, 35: 140}
            bpm = interval_to_bpm.get(target_interval, "Unknown")  # Default to 'Unknown' if no match

            # print(f"Target Interval: {target_interval}, BPM: {bpm}")
            print(f"BPM: {bpm}")

            synchronization_strength, _ = compute_synchronization_strength(
                tap_onsets=filtered_peaks_with_tactus,
                beat_onsets=filtered_peaks_test_y
            )
            print(f"Synchronization Strength: {synchronization_strength:.4f}")

            mean_asynchrony = compute_mean_asynchrony(
                tap_onsets=filtered_peaks_with_tactus,
                beat_onsets=filtered_peaks_test_y
            )
            print(f"Mean Asynchrony: {mean_asynchrony:.4f}")

            IDB = compute_inter_beat_deviation(
                tap_onsets=filtered_peaks_with_tactus,
                beat_onsets=filtered_peaks_test_y
            )
            print(f"Inter-Beat Deviation (IDB): {IDB:.4f}")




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

    # near_elements = []
    # phase_shift_errors = []
    #
    # # Loop through each angle in angles_with_tactus to find the closest angle in radius_angles
    # for i, angle in enumerate(angles_with_tactus):
    #     # Check if the corresponding distance is larger than 100
    #     if distances_with_tactus[i] > 0:
    #         # Skip this angle if the distance is larger than 100
    #         # continue
    #
    #         # Calculate the absolute differences between this angle and all angles in radius_angles
    #         differences = np.abs(radius_angles - angle)
    #
    #         # Find the index of the minimum difference (i.e., the closest angle in radius_angles)
    #         closest_index = np.argmin(differences)
    #         closest_angle = radius_angles[closest_index]
    #
    #         # Calculate the phase shift error
    #         phase_shift_error = (angle - closest_angle) / (2 * math.pi) * whole_clock * 6
    #
    #         # Store the result
    #         near_elements.append(closest_angle)
    #         phase_shift_errors.append(phase_shift_error)
    # Initialize lists for storing results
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
        errors_by_interval_wo_higher = {}
        errors_by_interval_single_layer = {}

        # Loop through each target_interval
        for target_interval in interbeat_intervals:
            test_y = torch.load(f'{save_path}/target_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()
            y_complex_pred_out = torch.load(f'{save_path}/final_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()
            start_sign = torch.load(f'{save_path}/tactus_start_pos({pattern})_{target_interval}.pt')

            motor_output_wo_tactus = torch.load(
                f'{save_path_wo_tactus}/final_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()

            motor_output_wo_higher = torch.load(
                f'{save_path_wo_higher}/final_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()
            motor_output_single_layer = torch.load(
                f'{save_path_single_layer}/tatum_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
                -1).detach().cpu().numpy()

            threshold = 30
            # if pattern == '10010' and target_interval == 95:
            #     threshold = 20
            # elif pattern == '1001001010':
            #     threshold = 22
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
            _, output_wo_tactus_timing_ls = calculate_ibis_from_output(motor_output_wo_tactus, threshold=70, height_threshold=25)
            _, output_wo_higher_timing_ls = calculate_ibis_from_output(motor_output_wo_higher, threshold=70, height_threshold=20)
            _, output_single_layer_timing_ls = calculate_ibis_from_output(motor_output_single_layer, threshold=70, height_threshold=20)

            # output_with_tactus_timing_ls = filtered_peaks_with_tactus
            # output_wo_tactus_timing_ls = filtered_peaks_wo_tactus

            target_timing_lst = target_timing_lst[(target_timing_lst > start_sign) & (target_timing_lst <= 12000)]
            output_with_tactus_timing_ls = output_with_tactus_timing_ls[(output_with_tactus_timing_ls > start_sign) & (output_with_tactus_timing_ls <= 12000)]
            output_wo_tactus_timing_ls = output_wo_tactus_timing_ls[(output_wo_tactus_timing_ls > start_sign) & (output_wo_tactus_timing_ls <= 12000)]
            output_wo_higher_timing_ls = output_wo_higher_timing_ls[(output_wo_higher_timing_ls > start_sign) & (output_wo_higher_timing_ls <= 12000)]
            output_single_layer_timing_ls = output_single_layer_timing_ls[(output_single_layer_timing_ls > start_sign) & (output_single_layer_timing_ls <= 12000)]
            # print(f'target_interval: {target_interval}')
            # # print(len(target_timing_lst))
            # # print(len(output_with_tactus_timing_ls))
            # # print(len(output_wo_tactus_timing_ls))
            # print(f'ratio_with_tactus_pattern{pattern} =', len(target_timing_lst) / len(output_with_tactus_timing_ls))
            # print(f'ratio_without_tactus_pattern{pattern} =', len(target_timing_lst) / len(output_wo_tactus_timing_ls))



            errors_by_interval_with_tactus[target_interval] = [calculate_error(target, output_with_tactus_timing_ls) for target in target_timing_lst]
            errors_by_interval_wo_tactus[target_interval] = [calculate_error(target, output_wo_tactus_timing_ls) for target in target_timing_lst]
            errors_by_interval_wo_higher[target_interval] = [calculate_error(target, output_wo_higher_timing_ls) for target in target_timing_lst]
            errors_by_interval_single_layer[target_interval] = [calculate_error(target, output_single_layer_timing_ls) for target in target_timing_lst]

            # errors_by_interval_with_tactus[target_interval] = [element / (target_interval * 6) for element in phase_shift_errors_with_tactus]
            # errors_by_interval_wo_tactus[target_interval] = [element / (target_interval * 6) for element in phase_shift_errors_wo_tactus]

        # Plot the box plot for this pattern with side-by-side comparisons
        fig, ax = plt.subplots(figsize=(10, 6))

        # Prepare data for plotting (side by side)
        # # positions_with_tactus = np.arange(len(interbeat_intervals)) * 2.0  # Offset positions for with tactus
        # positions_with_tactus = np.arange(len(interbeat_intervals)) * 1.0  # Offset positions for with tactus
        # # positions_wo_tactus = positions_with_tactus + 0.6  # Offset positions for without tactus
        # positions_wo_tactus = positions_with_tactus  # Offset positions for without tactus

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

        intervals_wo_higher = []
        errors_wo_higher = []

        for interval, errors in errors_by_interval_wo_higher.items():
            intervals_wo_higher.extend([int(interval*6)] * len(errors))
            errors_wo_higher.extend(errors)

        intervals_single_layer = []
        errors_single_layer = []

        for interval, errors in errors_by_interval_single_layer.items():
            intervals_single_layer.extend([int(interval*6)] * len(errors))
            errors_single_layer.extend(errors)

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

        data_wo_higher = pd.DataFrame({
            'Interval': intervals_wo_higher,
            'Error': errors_wo_higher,
            'Group': 'Without Higher Cognition'
        })

        data_single_layer = pd.DataFrame({
            'Interval': intervals_single_layer,
            'Error': errors_single_layer,
            'Group': 'With Single Layer'
        })


        # Combine the two dataframes
        # data_combined = pd.concat([data_with_tactus, data_wo_tactus])
        data_combined = pd.concat([data_with_tactus, data_single_layer, data_wo_tactus, data_wo_higher])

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
        # positions_with_tactus = np.arange(len(interbeat_intervals)) * 2.0  # Offset positions for with tactus
        # positions_wo_tactus = positions_with_tactus + 0.6  # Offset positions for without tactus

        positions_proposed_model = np.arange(len(interbeat_intervals)) * 3.0  # Offset positions for with tactus
        positions_single_layer = positions_proposed_model + 0.6  # Offset positions for without tactus
        positions_wo_tactus = positions_single_layer + 0.6  # Offset positions for without tactus
        positions_wo_higher = positions_wo_tactus + 0.6  # Offset positions for without tactus

        # Plot box plots for with and without tactus
        # Plot box plots for with and without tactus without outliers
        ax.boxplot(errors_by_interval_with_tactus.values(), positions=positions_proposed_model, widths=0.4,
                   patch_artist=True, boxprops=dict(facecolor=reds[-1]), labels=scaled_ds_interbeat_intervals,
                   showfliers=False)
        ax.boxplot(errors_by_interval_single_layer.values(), positions=positions_single_layer, widths=0.4,
                   patch_artist=True, boxprops=dict(facecolor=blues[-1]),
                   showfliers=False)
        ax.boxplot(errors_by_interval_wo_tactus.values(), positions=positions_wo_tactus, widths=0.4,
                   patch_artist=True, boxprops=dict(facecolor=yellows[-1]),
                   showfliers=False)
        ax.boxplot(errors_by_interval_wo_higher.values(), positions=positions_wo_higher, widths=0.4,
                   patch_artist=True, boxprops=dict(facecolor=greens[-1]),
                   showfliers=False)

        # ax.boxplot(errors_by_interval_with_tactus.values(), positions=positions_with_tactus, widths=0.4,
        #            patch_artist=True, boxprops=dict(facecolor=reds[-1]), labels=scaled_ds_interbeat_intervals)
        # ax.boxplot(errors_by_interval_wo_tactus.values(), positions=positions_wo_tactus, widths=0.4,
        #            patch_artist=True, boxprops=dict(facecolor=blues[-1]))


        # Set x-axis label and title
        ax.set_xlabel('Basic Inter-beat Interval (ms)')
        ax.set_ylabel('Leading time (ms)')
        # ax.set_title(f'Phase Shift Error Box Plot for Pattern {pattern} (With and Without Tactus)')

        # Create a custom legend
        l1 = plt.Line2D([0], [0], color=reds[-1], lw=4, label='Proposed Model')
        l2 = plt.Line2D([0], [0], color=blues[-1], lw=4, label='With Single Layer')
        l3 = plt.Line2D([0], [0], color=yellows[-1], lw=4, label='Without Tactus')
        l4 = plt.Line2D([0], [0], color=greens[-1], lw=4, label='Without Higher Cognition')
        ax.legend(handles=[l1, l2, l3, l4])

        # Set custom x-ticks in the middle of each interval group
        middle_positions = positions_proposed_model + 0.3  # Middle point between the two box plots for each interval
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
            plt.savefig(f'{save_path_figure}/fig_ablation_box_{pattern}.pdf', dpi=300)


        # Show the plot
        plt.show()


### Feedback
if plot_fb_IBI_distribution:
    # Initialize a DataFrame to store the errors
    errors_df = pd.DataFrame(columns=['Pattern', 'Target_IBI', 'Error'])

    # # load the motor from the pattern
    # for pattern in rhythm_patterns:
    #     for target_interval in interbeat_intervals:
    #         # Load the model output from the file
    #         y_complex_pred_out = torch.load(f'{save_path}/final_output({pattern})_{target_interval}.pt').squeeze(
    #             0).squeeze(-1).detach().cpu().numpy()
    #         start_sign = torch.load(f'{save_path}/tactus_start_pos({pattern})_{target_interval}.pt')
    #
    #
    #         # Calculate IBIs from the output
    #         _, feedback_timing_lst = calculate_ibis_from_output(y_complex_pred_out, height_threshold=20)
    #
    #         feedback_timing_lst = feedback_timing_lst[feedback_timing_lst >= 12000]
    #         # actual_ibis = np.diff(feedback_timing_lst)
    #
    #         filtered_peaks = feedback_timing_lst - feedback_timing_lst[0]
    #         whole_circle = len(pattern) * target_interval
    #
    #         normalized_timings = [t / whole_circle for t in filtered_peaks]
    #         angles = [2 * np.pi * t for t in normalized_timings]
    #         angles = angles[1:]
    #         distances = [filtered_peaks[i] - filtered_peaks[i - 1] for i in range(1, len(filtered_peaks))]
    #
    #         # Create a polar plot
    #         plt.figure(figsize=(6, 6))
    #         ax = plt.subplot(111, projection='polar')
    #
    #         # Plot each peak as a point on the circle
    #         lines1, = ax.plot(angles, distances, 'o', label='label', markerfacecolor='None', markeredgecolor=reds[0],
    #                           alpha=1)
    #
    #         # Customize the angle labels to show radians
    #         ax.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2])
    #         ax.set_xticklabels(['0', r'$\frac{\pi}{2}$', r'$\pi$', r'$\frac{3\pi}{2}$'],
    #                            color='black', fontdict={'size': 12})
    #
    #         # ax.set_xticks([6 * np.pi / 5])
    #         # ax.set_xticklabels([ r'$\frac{2\pi}{3}$'], color='blue', fontdict={'size': 12})
    #
    #         # Change the color of the radius lines
    #         # ax.xaxis.set_tick_params(width=2, colors='blue')
    #
    #         # Add title to the polar plot
    #         ax.set_title(f'{pattern}_{target_interval}', va='bottom')
    #
    #         # Find the positions of all '1's in the pattern
    #         positions = [i for i, char in enumerate(pattern) if char == '1']
    #
    #         # Calculate the angle corresponding to each position
    #         radius_angles = [pos / len(pattern) * 2 * np.pi for pos in positions]
    #
    #         # radius_angle = 2 * np.pi / 3
    #         for radius_angle in radius_angles:
    #             ax.plot([radius_angle, radius_angle], [0, max(distances)], color='blue', linestyle='-', linewidth=2)
    #
    #         if save_fig:
    #             plt.savefig(f'{save_path_figure}/fig_motor_output_for_feedback_{pattern}_{target_interval}.png')
    #
    #         plt.show()


    data_list = []

    for pattern in rhythm_patterns:
        for target_interval in interbeat_intervals:
            # Load the model output from the file
            y_complex_pred_out = torch.load(f'{save_path}/final_output({pattern})_{target_interval}.pt').squeeze(
                0).squeeze(-1).detach().cpu().numpy()
            start_sign = torch.load(f'{save_path}/tactus_start_pos({pattern})_{target_interval}.pt')


            # Calculate IBIs from the output
            _, feedback_timing_lst = calculate_ibis_from_output(y_complex_pred_out, height_threshold=20)

            feedback_timing_lst = feedback_timing_lst[feedback_timing_lst >= 12000]
            # actual_ibis = np.diff(feedback_timing_lst)/target_interval
            actual_ibis = np.diff(feedback_timing_lst)


            # # Your provided code to load model outputs and calculate intervals
            # for pattern in rhythm_patterns:
            #     for target_interval in interbeat_intervals:
            #         # Load the model output from the file
            #         y_tactus_out = torch.load(f'{save_path}/tactus_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(
            #             -1).detach().cpu().numpy()

            # # Calculate the inter-beat intervals
            # interval, _ = calculate_ibis_from_output(y_tactus_out, height_threshold=0)

            # Store the data in the list for plotting later
            for value in actual_ibis / target_interval:
                data_list.append([pattern, int(target_interval * 6), value])

    # Convert the data into a long format DataFrame for seaborn
    df = pd.DataFrame(data_list, columns=['Pattern', 'Target Interval', 'Interval'])

    # Plotting violin plots for each pattern
    for pattern in rhythm_patterns:
        plt.figure(figsize=(10, 6))
        sns.violinplot(x='Target Interval', y='Interval', data=df[df['Pattern'] == pattern], color=reds[-1])

        # Add horizontal lines at y=2 and y=3
        # plt.axhline(y=2, color='red', linestyle='--', label='y=2')
        # plt.axhline(y=3, color='blue', linestyle='--', label='y=3')
        # plt.axhline(y=5, color='green', linestyle='--', label='y=5')

        plt.title(f'Violin Plot for Pattern {pattern}')
        plt.xlabel('Basic Inter-Beat Interval (ms)')
        plt.ylabel('Interval Ratio Distribution')

        # Show the legend for the horizontal lines
        plt.legend()

        if save_fig:
            plt.savefig(f'{save_path_figure}/fig_motor_output_for_feedback_{pattern}_{target_interval}.pdf', dpi=300)
        # Show the plot
        plt.show()



'''Neural activities visualization'''
if plot_neuron_activity:
    n_neurons = 1600
    sampling_rate = 166.67  # Hz
    # sampling_rate = 250  # Hz
    ds = 6

    for pattern in rhythm_patterns:
        for target_interval in interbeat_intervals:
            test_y = torch.load(f'{save_path_EEG}/target_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(-1).detach().cpu().numpy()
            motor_state = torch.load(f'{save_path_EEG}/motor_states({pattern})_{target_interval}.pt')
            start_sign = torch.load(f'{save_path_EEG}/tactus_start_pos({pattern})_{target_interval}.pt')
            y_complex_pred_out = torch.load(f'{save_path_EEG}/final_output({pattern})_{target_interval}.pt').squeeze(0).squeeze(-1).detach().cpu().numpy()

            # neural_data = motor_state.T[:1600, start_sign + 100:]
            # neural_data = neural_data.detach().cpu()


            # Define frequency bands and preprocess neural data
            # frequency_bands = [(i, i + 1) for i in range(1, 30, 1)]
            frequency_bands = [(i, i + 3) for i in np.arange(1, 30, 3)]
            # neural_data = motor_state.T[:1600, start_sign + 2000:start_sign + 2000 + 1000].detach().cpu().numpy()
            neural_data = motor_state.T[:1600, :].detach().cpu().numpy()
            time_steps = np.size(neural_data, -1)

            # Initialize a matrix to store the relative change in activity across all neurons
            relative_change_matrix = np.zeros((len(frequency_bands), time_steps - 1))

            # Process each frequency band
            for idx, (lowcut, highcut) in enumerate(frequency_bands):
                beta_band_data = np.zeros_like(neural_data)
                for i in range(n_neurons):
                    beta_band_data[i, :] = bandpass_filter(neural_data[i, :], lowcut, highcut, sampling_rate)

                beta_envelope = np.abs(hilbert(beta_band_data, axis=1))
                beta_envelope_normalized = beta_envelope

                # weight mean
                pt_file = f'/home/zhyuan/Desktop/ESN/checkpoint/euler_human_like_esn_0.03_1000samples_4.pt'
                new_m = torch.load(pt_file)
                # Reshape W_out to [1600, 1] for broadcasting
                W_out_reshaped = new_m.W_out.T.detach().cpu()  # Shape [1600, 1]

                # Convert beta_envelope_normalized to a PyTorch tensor if it's a NumPy array
                beta_envelope_normalized = torch.tensor(beta_envelope_normalized,
                                                        dtype=torch.float32)  # Shape [1600, 20000]


                # Calculate weighted sum
                weighted_sum = torch.matmul(W_out_reshaped.T, beta_envelope_normalized)  # Shape [20000, 1]

                # Calculate the weighted mean
                weighted_mean = weighted_sum / W_out_reshaped.sum()  # Normalizing by sum of weights

                # Convert weighted_mean to a 1D tensor (if needed)
                weighted_mean = weighted_mean.squeeze()  # Shape [20000]

                # combined_activity = np.mean(beta_envelope_normalized, axis=0)
                combined_activity = weighted_mean
                relative_change = np.diff(combined_activity[:]) / combined_activity[:-1] * 100

                relative_change_matrix[idx, :] = relative_change

            # Prepare the figure with two subplots using GridSpec
            fig = plt.figure(figsize=(12, 6))
            gs = GridSpec(3, 1, height_ratios=[1, 8, 1], hspace=0.2)  # Adjust height ratios and increase hspace

            # Plot the small bar plot on top
            ax1 = fig.add_subplot(gs[0])
            length = 600
            ax1.imshow(np.expand_dims(test_y[start_sign + 2000 - 33:start_sign + 2000 + length - 33], axis=0),
                       aspect='auto', cmap='Reds', extent=[0, length, 0, 1])
            ax1.set_xlim(0, length)  # Ensure the bar has the same x-axis length as the heatmap
            ax1.set_xticks([])  # Remove x-axis labels
            ax1.set_yticks([])  # Remove y-axis labels
            ax1.set_ylabel('stim.', rotation=0, labelpad=10, ha='right', va='center')

            # Plot the heatmap for neural activity across time and frequency
            ax2 = fig.add_subplot(gs[1])
            im = ax2.imshow(relative_change_matrix[:, start_sign + 2000:start_sign + 2000 + length], aspect='auto', cmap='jet', origin='lower',
                            extent=[0, length, 1, 30], vmin=-4, vmax=4)
            # ax2.set_xlim(0, length)  # Match the x-axis length with the bar plot
            def multiply_by_4(x, _):
                return int(x * ds)

            # Apply the formatter to the x-axis
            ax2.xaxis.set_major_formatter(FuncFormatter(multiply_by_4))
            ax2.set_xlabel('Time (ms)')
            ax2.set_ylabel('Frequency (Hz)')
            ax2.set_yticks(ticks=np.arange(1, 30, 5))

            # Add a colorbar below the heatmap
            cbar_ax = fig.add_subplot(gs[2])  # New axis for colorbar
            fig.colorbar(im, cax=cbar_ax, orientation='horizontal')
            cbar_ax.set_xlabel('Activity Change Ratio')
            cbar_ax.xaxis.set_label_position('bottom')

            # Adjust the axis positions manually to align the bar and heatmap content
            box1 = ax1.get_position()
            box2 = ax2.get_position()
            ax1.set_position([box2.x0, box1.y0, box2.width, box1.height])
            ax2.set_position([box2.x0, box2.y0, box2.width, box2.height])
            cbar_ax.set_position([box2.x0, box2.y0 - 0.15, box2.width, 0.04])  # Adjust colorbar position

            # Save the figure if required
            if save_fig:
                plt.savefig(f'{save_path_figure}/Neural_Activities_Over_Time_{pattern}_{target_interval}.png', dpi=150)

            # Display the figure
            plt.show()


            # # Ensure hidden_states is on CPU
            # hidden_states = motor_state[:1600, :].unsqueeze(0).detach().cpu()
            #
            # # Compute FFT along the time_steps dimension (dim=1)
            # fft_values = torch.fft.fft(hidden_states, dim=1)
            #
            # # Take the absolute value of the FFT results
            # fft_values = torch.abs(fft_values)
            #
            # # define pi_frequency
            # pi_frequency = 100 / 1.2
            #
            # f_s = 2 * pi_frequency
            #
            # batch_size, time_step, n_feature = hidden_states.shape
            # magnitude = torch.abs(fft_values)
            #
            # # bin
            # frequencies = np.linspace(0, pi_frequency, time_step // 2)
            # extended_frequencies = np.repeat(frequencies, n_feature)
            #
            # one_third = len(extended_frequencies) // 2
            #
            # for j in range(batch_size):
            #     concatenated_magnitude = magnitude[j, :time_step // 2].reshape(-1).numpy()
            #
            #     # frequency domain
            #     plt.figure(figsize=(20, 10))
            #     plt.plot(extended_frequencies[:one_third], concatenated_magnitude[:one_third], color='#0E6DB3')
            #     plt.title(f"Hidden states FFT Spectrum with Internal Noise({pattern})")
            #     plt.xlabel("Frequency (Hz)")
            #     plt.ylabel("Magnitude")
            #     # neural_data = np.random.randn(n_neurons, time_steps)
            #     # plt.ylim(-0.2, 1000)
            #     if save_fig:
            #         plt.savefig(
            #             f'{save_path}/Hidden_states_FFT_Magnitude({pattern}).png')
            #     plt.show()



            '''lowcut = 12   # Hz
            highcut = 20  # Hz

            beta_band_data = np.zeros_like(neural_data.detach().cpu())
            for i in range(n_neurons):
                beta_band_data[i, :] = bandpass_filter(neural_data[i, :], lowcut, highcut, sampling_rate)

            beta_envelope = np.abs(hilbert(beta_band_data, axis=1))

            # Normalize  (Z-score)
            # beta_envelope_normalized = (beta_envelope - np.mean(beta_envelope, axis=1, keepdims=True)) / np.std(
            #     beta_envelope, axis=1, keepdims=True)
            beta_envelope_normalized = beta_envelope

            # Combine
            combined_activity = np.mean(beta_envelope_normalized, axis=0)

            # p2, _ = find_peaks(combined_activity, height=0)
            # print(p2)
            # print(np.diff(p2))
            # relative_change = np.diff(combined_activity[:]) / combined_activity[:-1] * 100

            plt.figure(figsize=(20, 6))
            plt.plot(test_y[start_sign + 100:], colors[3], label=f'complex_pattern_reference')
            plt.plot(y_complex_pred_out[start_sign + 100:], colors[2], label=f'final_pred')
            # plt.plot(y_long_term_out.data, 'b', label=f'matrix_switch')
            plt.plot(combined_activity * 100, label='Combined Neuronal Activity')
            # plt.plot(relative_change / 10, label='Combined Neuronal Activity change rate')


            plt.title(f'Combined Normalized Neural Beta ({lowcut}-{highcut} Hz) Activity Over Time({pattern})')
            plt.xlabel('Time (ms)')
            plt.ylabel('Normalized Beta Activity')
            plt.legend()
            if save_fig:
                plt.savefig(
                    f'{save_path_figure}/Combined Normalized Neural Beta ({lowcut}-{highcut} Hz) Activity Over Time({pattern}).pdf', dpi=300)
            plt.show()'''


            # # Define the frequency bands of interest (here we're using a single beta band)
            # # frequency_bands = [(8, 12), (18, 22)]  # You can add more tuples for different bands
            # # frequency_bands = [(i, i + 1) for i in range(2, 30)]  # 1 Hz intervals from 0 to 30 Hz
            # frequency_bands = [(i, i + 2) for i in range(1, 30, 2)]
            # # frequency_bands = [(round(i, 2), round(i + 0.2, 2)) for i in np.arange(0, 30, 0.2)]
            # # frequency_bands = [(18, 22)]
            # # neural_data = motor_state.T[:1600, start_sign + 100:].detach().cpu().numpy()
            # neural_data = motor_state.T[:1600, start_sign + 100:start_sign + 100 + 1000].detach().cpu().numpy()
            # time_steps = np.size(neural_data, -1)
            #
            # # Initialize a matrix to store the relative change in activity across all neurons
            # relative_change_matrix = np.zeros((len(frequency_bands), time_steps-1))
            #
            # # Process each frequency band
            # for idx, (lowcut, highcut) in enumerate(frequency_bands):
            #     # Apply the bandpass filter and calculate the Hilbert transform
            #     beta_band_data = np.zeros_like(neural_data)
            #     for i in range(n_neurons):
            #         beta_band_data[i, :] = bandpass_filter(neural_data[i, :], lowcut, highcut, sampling_rate)
            #
            #     # Calculate the Hilbert transform to get the envelope
            #     beta_envelope = np.abs(hilbert(beta_band_data, axis=1))
            #
            #     # Normalize the envelope (Z-score)
            #     # beta_envelope_normalized = (beta_envelope - np.mean(beta_envelope, axis=1, keepdims=True)) / np.std(
            #     #     beta_envelope, axis=1, keepdims=True)
            #
            #     beta_envelope_normalized = beta_envelope
            #
            #     # Combine the normalized activities across neurons
            #     combined_activity = np.mean(beta_envelope_normalized, axis=0)
            #     # combined_activity = beta_envelope_normalized
            #
            #     # Calculate the relative change percentage compared to the previous time step
            #     relative_change = np.diff(combined_activity[:]) / combined_activity[:-1] * 100
            #
            #     # Store the relative change for this frequency band
            #     relative_change_matrix[idx, :] = relative_change
            #
            # # Plotting the heatmap for neural activity across time and frequency
            # plt.figure(figsize=(20, 8))
            # plt.imshow(relative_change_matrix, aspect='auto', cmap='viridis', origin='lower',
            #            extent=[0, time_steps, 0, len(frequency_bands)], vmin=-2, vmax=2)
            # # plt.imshow(relative_change, aspect='auto', cmap='coolwarm', vmin=-2, vmax=2)
            #
            #
            # # Adding labels and title
            # plt.colorbar(label='Combined Neural Activity')
            # plt.xlabel('Time (ms)')
            # plt.ylabel('Frequency Band Index')
            # plt.yticks(ticks=np.arange(len(frequency_bands)), labels=[f'{low} Hz' for low, high in frequency_bands])
            # # plt.xlim( 5000, 10000)
            # plt.title('Neural Activities Over Time Across Different Frequencies')
            #
            # if save_fig:
            #     plt.savefig(
            #         f'{save_path}/Combined Normalized Neural Beta Spectrum_{pattern}_{target_interval}.png')
            # plt.show()
            # # exit()


import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import itertools
import os

save_path_figure = f'/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/final_patterns_figures'

save_fig = True

# colors = ['#5CAAD7', '#D35B4D', '#E8B547']
colors = ['#5CAAD7', '#D35B4D', '#E8B547', '#4A6C4C']

blues = ['#115699', '#0E6DB3', '#5CAAD7', '#95C6DE']
reds = ['#8E0D29', '#BB1E38', '#D35B4D', '#F6BCA9']
yellows = ['#E19D49', '#E8B547', '#EFC99B']
greens = ['#365C3B', '#4A6C4C', '#7DA47C', '#ABD0A7']

compare_tatum = False
compare_tactus_ibi_across_BPM = True
compare_motor_ibi_across_BPM = True

if compare_tatum:
    # Data from the table
    models = ["GRU", "TFTransformer", "Ours (before)", "Ours (after)"]
    rhythm_patterns = ["101001", "101000", "10101001", "1001001010", "10110010", "101010100100"]
    data = {
        "BPM 60": [
            [266.88, 383.10, 264.48, 316.73, 262.37, 299.10],  # GRU
            [271.66, 586.76, 262.63, 427.42, 275.97, 455.40],  # TFTransformer
            [568.90, 615.94, 604.71, 699.64, 568.49, 701.93],  # Ours (before)
            [497.31, 750.57, 497.81, 497.61, 498.13, 748.57],  # Ours (after)
        ],
        "BPM 100": [
            [184.99, 228.81, 174.37, 193.22, 170.11, 184.76],
            [235.30, 223.10, 209.62, 189.65, 191.46, 186.68],
            [544.67, 458.91, 456.74, 514.21, 407.42, 483.00],
            [900.00, 600.00, 482.33, 428.78, 498.13, 515.39],
        ],
        "BPM 140": [
            [152.95, 181.11, 148.96, 150.41, 141.01, 148.13],
            [158.22, 205.22, 150.02, 151.36, 157.67, 154.74],
            [322.69, 527.25, 307.95, 330.27, 330.77, 298.88],
            [421.50, 420.27, 419.89, 525.41, 420.00, 503.21],
        ],
    }

    # BPM-to-radius mapping
    bpm_radius_map = {
        "BPM 60": 500,
        "BPM 100": 300,
        "BPM 140": 210,
    }

    # Function to create radar plot
    def radar_plot(data, bpm, rhythm_patterns, models):
        num_vars = len(rhythm_patterns)

        # Compute angle for each axis
        angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
        angles += angles[:1]  # Close the circle

        # Prepare data for seaborn-style plot
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

        # Plot each model
        for model_idx, model_name in enumerate(models):
            values = data[bpm][model_idx]
            values += values[:1]  # Close the circle
            ax.plot(angles, values, label=model_name, color=colors[model_idx], linewidth=2)

        # Add a colorful circle as a grid overlay
        circle_radius = bpm_radius_map[bpm]
        ax.plot(np.linspace(0, 2 * np.pi, 100), [circle_radius] * 100, color="black", linestyle="--", linewidth=1.5, alpha=0.7)
        if bpm == "BPM 100":
            ax.plot(np.linspace(0, 2 * np.pi, 100), [circle_radius * 2] * 100, color="black", linestyle="--", linewidth=1.5,
                    alpha=0.7)
            ax.plot(np.linspace(0, 2 * np.pi, 100), [circle_radius * 3] * 100, color="black", linestyle="--",
                    linewidth=1.5,
                    alpha=0.7)
        if bpm == "BPM 140":
            ax.plot(np.linspace(0, 2 * np.pi, 100), [circle_radius * 2] * 100, color="black", linestyle="--", linewidth=1.5,
                    alpha=0.7)
            ax.plot(np.linspace(0, 2 * np.pi, 100), [circle_radius * 3] * 100, color="black", linestyle="--",
                    linewidth=1.5,
                    alpha=0.7)

        # Add labels and titles
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)

        # Add labels for each rhythm pattern
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(rhythm_patterns, fontsize=20)

        # Set the range for the radial axis
        # ax.set_ylim(0, max(max(values) for values in data[bpm]))
        ax.set_ylim(0, 900)

        # Add a legend and title
        # ax.legend(loc="upper right", bbox_to_anchor=(1.2, 1.1), fontsize=16)
        ax.legend(loc="upper right", fontsize=16)
        # ax.set_title(f"Radar Plot for {bpm}", size=16, y=1.1)
        if save_fig:
            plt.savefig(f'{save_path_figure}/pretrain_compare_{bpm}.pdf', dpi=300)

        plt.show()

    # Create radar plots for each BPM
    for bpm in data.keys():
        radar_plot(data, bpm, rhythm_patterns, models)

# def line_plot(data, measurements, rhythm_patterns):
#     for measurement in measurements:
#         plt.figure(figsize=(10, 6))
#
#         # Plot each BPM
#         for bpm in data[measurement].keys():
#             plt.plot(rhythm_patterns, data[measurement][bpm], label=bpm, marker="o")
#
#         # Add labels, legend, and title
#         plt.xlabel("Rhythm Patterns", fontsize=12)
#         plt.ylabel(measurement, fontsize=12)
#         # plt.title(f"Comparison of {measurement} across BPMs", fontsize=14)
#         plt.legend(title="BPM", fontsize=10)
#         plt.grid(True, linestyle="--", alpha=0.7)
#
#         # Show the plot
#         plt.tight_layout()
#         plt.show()

def line_plot(data, measurements, rhythm_patterns, layer_name):
    # Define a list of markers
    # markers = ['o', 's', 'D', '^', 'v', 'p', '*', 'H', 'X']
    markers = ['o', 's', 'D']
    colors = ['#5CAAD7', '#D35B4D', '#E8B547']

    # Use a larger pool of colors from CSS4_COLORS
    # colors = list(CSS4_COLORS.values())

    color_marker_cycle = itertools.cycle(zip(colors, markers))

    # Loop through each measurement
    for measurement in measurements:
        plt.figure(figsize=(10, 6))

        # Plot each BPM with a unique color and marker
        for bpm in data[measurement].keys():
            color, marker = next(color_marker_cycle)
            plt.plot(
                rhythm_patterns,
                data[measurement][bpm],
                label=f"{bpm}",
                marker=marker,
                color=color,
                linestyle='-',
                markersize=8
            )

        # Add labels, legend, and title
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.xlabel("Rhythm Patterns", fontsize=22)
        plt.ylabel(measurement, fontsize=22)
        # plt.title(f"Comparison of {measurement} across BPMs", fontsize=14)
        plt.legend(title="", fontsize=16)
        # plt.grid(True, linestyle="--", alpha=0.7)

        # Show the plot
        plt.tight_layout()
        if save_fig:
            plt.savefig(f'{save_path_figure}/measurements_{measurement}_{layer_name}.pdf', dpi=300)

        plt.show()


def bar_plot(data, measurements, rhythm_patterns, layer_name):
    """
    Draws grouped bar plots for each measurement across different BPM values.

    Parameters:
    -----------
    data : dict
        Nested dictionary in the format:
        data[measurement][bpm] = list of values corresponding to each rhythm pattern.
    measurements : list
        List of measurement names (e.g., ['avg', 'std']).
    rhythm_patterns : list
        List of categories on the x-axis (e.g., ['pattern1', 'pattern2', ...]).
    layer_name : str
        String to include in the figure filename if saving.
    save_fig : bool, optional
        Whether to save the figure as a PDF. Defaults to False.
    save_path_figure : str, optional
        Path to save the figure if save_fig is True. Defaults to current directory.
    """

    # Define a small set of colors for cycling
    colors = ['#5CAAD7', '#D35B4D', '#E8B547']
    color_cycle = itertools.cycle(colors)

    # Bar width for grouped bars
    bar_width = 0.15

    # Convert rhythm patterns to a numpy array for indexing
    x = np.arange(len(rhythm_patterns))

    for measurement in measurements:
        plt.figure(figsize=(10, 6))

        # Reset color cycle for each measurement so bars use the same color order
        color_cycle = itertools.cycle(colors)

        # List all BPM keys in one place (sorted or in the order they appear)
        bpm_list = list(data[measurement].keys())

        # Number of BPM groups
        n_bpm = len(bpm_list)

        for i, bpm in enumerate(bpm_list):
            # Get the next color in the cycle
            color = next(color_cycle)

            # Plot each set of bars offset on the x-axis
            plt.bar(
                x + i * bar_width,
                data[measurement][bpm],
                width=bar_width,
                color=color,
                label=f'{bpm}'
            )

        # Set x-tick labels in the center of the group
        plt.xticks(
            x + bar_width * (n_bpm - 1) / 2,
            rhythm_patterns,
            fontsize=16, rotation=20
        )
        plt.yticks(fontsize=16)
        plt.xlabel("Rhythm Patterns", fontsize=22)
        plt.ylabel(measurement, fontsize=22)
        plt.legend(fontsize=16)

        # Optional: Add tight layout for better spacing
        plt.tight_layout()

        # Save the figure if requested
        if save_fig:
            plt.savefig(f'{save_path_figure}/measurements_{measurement}_{layer_name}.pdf', dpi=300)

        plt.show()


def draw_separate_heatmaps(data, rhythm_patterns, layer_name):
    """
    Draws separate heatmap figures for each measurement in the provided data.

    Parameters
    ----------
    data : dict
        Dictionary of the form:
            data[measurement][bpm] = [val1, val2, ...]
        where measurement is e.g. "Synchronization Strength",
        bpm is e.g. "BPM 60", "BPM 100", etc.,
        and the list of values corresponds to rhythm patterns.

    rhythm_patterns : list
        List of names for each category on the x-axis.

    save_fig : bool, optional
        Whether to save the resulting figures to disk. Defaults to False.

    save_path_figure : str, optional
        Directory path to save the figures if save_fig is True.
        Defaults to current directory ("./").
    """


    # Iterate over each measurement
    for measurement in data.keys():
        # Extract BPMs and ensure consistent numerical ordering
        bpm_keys = sorted(data[measurement].keys(), key=lambda x: int(x.split()[1]))
        bpm_labels = bpm_keys  # e.g., ["BPM 60", "BPM 100", "BPM 140"]

        # Build a 2D matrix: rows = Rhythm Patterns, columns = BPMs
        matrix = []
        for pattern in rhythm_patterns:
            row = []
            for bpm in bpm_keys:
                # Find the index of the current pattern
                pattern_idx = rhythm_patterns.index(pattern)
                # Append the corresponding value
                row.append(data[measurement][bpm][pattern_idx])
            matrix.append(row)

        # Convert to NumPy array for easier manipulation
        matrix = np.array(matrix)

        # Determine if the data contains negative values
        has_negative = np.any(matrix < 0)

        # Choose color map based on data
        if has_negative:
            cmap = "coolwarm"  # Diverging color map for data with negative values
            center = 0
        else:
            cmap = "YlOrRd"    # Sequential color map for all positive data
            center = None

        # Create a new figure
        plt.figure(figsize=(8, 6))
        # sns.set_style("whitegrid")

        # Create the heatmap
        ax = sns.heatmap(
            matrix,
            annot=True,
            fmt=".2f",
            cmap=cmap,
            center=center,
            linewidths=.5,
            cbar_kws={"shrink": .8},
            xticklabels=bpm_labels,
            yticklabels=rhythm_patterns,
            annot_kws={"size": 15}  # Adjust the font size here
        )

        # Set titles and labels
        # plt.title(f"{measurement} Across BPMs and Rhythm Patterns", fontsize=16, pad=16)
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.xlabel("BPM", fontsize=22)
        plt.ylabel("Rhythm Patterns", fontsize=22)

        # Adjust layout for better spacing
        plt.tight_layout()

        # Save the figure if requested
        if save_fig:
            # Replace spaces and special characters in measurement name for filename
            safe_measurement = measurement.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
            filename = f"{safe_measurement}_{layer_name}.pdf"
            plt.savefig(os.path.join(save_path_figure, filename), dpi=300)
            print(f"Saved heatmap for '{measurement}' as '{filename}'.")

        # Show the plot
        plt.show()

if compare_tactus_ibi_across_BPM:
    # Data from the table
    measurements = ["Synchronization Strength", "Mean Asynchrony", "Inter-Beat Deviation (IDB)"]
    rhythm_patterns = ["101001", "101000", "10101001", "1001001010", "10110010", "101010100100"]
    data = {
        "Synchronization Strength": {
            "BPM 60": [0.9975, 0.9998, 0.9992, 0.9989, 0.9977, 0.9977],
            "BPM 100": [0.9934, 0.9996, 0.9979, 0.9947, 0.9883, 0.9883],
            "BPM 140": [0.9640, 0.9313, 0.9731, 0.8386, 0.9721, 0.9721],
        },
        "Mean Asynchrony": {
            "BPM 60": [2.8750, 3.5000, 3.6250, -7.2500, 8.7500, 8.7500],
            "BPM 100": [-4.2308, -4.2308, 0.6000, -11.3250, -22.0000, -22.0000],
            "BPM 140": [9.2105, -83.8947, -39.1351, 45.6216, -31.6757, -31.6757],
        },
        "Inter-Beat Deviation (IDB)": {
            "BPM 60": [0.0154, 0.0037, 0.0062, 0.0087, 0.0100, 0.0100],
            "BPM 100": [0.0257, 0.0058, 0.0122, 0.0206, 0.0203, 0.0203],
            "BPM 140": [0.0613, 0.4847, 0.0388, 0.0971, 0.0258, 0.0258],
        },
    }


    # Generate line plots for all measurements
    # line_plot(data, measurements, rhythm_patterns, "tactus")
    draw_separate_heatmaps(data, rhythm_patterns, "tactus")



if compare_motor_ibi_across_BPM:
    # Data from the table
    # Parsing the LaTeX table into the desired data format

    measurements = ["Synchronization Strength", "Mean Asynchrony", "Inter-Beat Deviation (IDB)"]
    rhythm_patterns = ["101001", "101000", "10101001", "10010", "1001001010", "10110010", "101010100100"]

    # Extracting data from the LaTeX table and organizing it into the desired format
    data = {
        "Synchronization Strength": {
            "BPM 60": [0.9558, 0.9347, 0.9957, 0.9915, 0.9905, 0.8857, 0.9918],
            "BPM 100": [0.9648, 0.9997, 0.8527, 0.9991, 0.9985, 0.9511, 0.8779],
            "BPM 140": [0.4760, 0.9913, 0.5162, 0.9665, 0.8046, 0.4014, 0.7171],
        },
        "Mean Asynchrony": {
            "BPM 60": [-47.3750, -30.5625, -26.7500, 11.3684, 8.8421, 1.3750, -15.7500],
            "BPM 100": [-40.9091, 6.1154, -44.7342, -5.7188, 1.3125, 7.1250, 29.6308],
            "BPM 140": [-32.9735, -6.6316, -20.9730, -13.7143, -48.8090, -23.6216, 61.3548],
        },
        "Inter-Beat Deviation (IDB)": {
            "BPM 60": [0.2780, 0.0494, 0.1868, 0.3919, 0.1999, 0.1676, 0.1479],
            "BPM 100": [0.0373, 0.0010, 0.2826, 0.0161, 0.0120, 0.1323, 0.2154],
            "BPM 140": [0.1681, 0.0215, 0.1651, 0.0692, 0.1023, 0.4541, 0.1271],
        },
    }

    # Generate line plots for all measurements
    # line_plot(data, measurements, rhythm_patterns, "motor")
    # bar_plot(data, measurements, rhythm_patterns, "motor")
    draw_separate_heatmaps(data, rhythm_patterns, "motor")

"""
Independent Test Script: Motor Layer β Activity Analysis
Purpose: Determine if β-band activity is stimulus-locked or artifact
Author: Claude
Date: 2025-01-31
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from scipy.signal import welch, find_peaks, butter, sosfilt, hilbert
from scipy.stats import pearsonr
import pandas as pd

# ============================================================================
# Configuration parameters
# ============================================================================

# File paths. Update these to match your local paths if needed.
SAVE_PATH_EEG = '/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/final_patterns_results'
SAVE_PATH_FIGURE = '/home/zhyuan/Desktop/ESN/complex_pattern_saved_results/final_patterns_figures'

# Test parameters
TEST_PATTERNS = ['101001', '101000', '10010', '1001001010']
TEST_INTERVALS = [83, 50, 35]  # Corresponds to 60, 100, and 140 BPM

# Signal processing parameters
N_NEURONS = 1600
SAMPLING_RATE = 166.67  # Hz
DS = 6  # Downsampling factor in ms

# Frequency band definitions
DELTA_BAND = (1, 4)
THETA_BAND = (4, 8)
BETA_BAND = (13, 30)

# ============================================================================
# Utility functions
# ============================================================================

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    """Apply a bandpass filter."""
    nyquist = 0.5 * fs
    low = lowcut / nyquist
    high = highcut / nyquist
    b, a = butter(order, [low, high], btype='band')
    from scipy.signal import filtfilt
    y = filtfilt(b, a, data)
    return y

def calculate_band_power(signal, freqs, psd, band):
    """Calculate mean power in a specific frequency band."""
    band_idx = (freqs > band[0]) & (freqs < band[1])
    return np.mean(psd[band_idx]) if np.any(band_idx) else 0

def find_beat_peaks(signal, threshold=30, min_distance=30):
    """Find beat peaks in a signal."""
    peaks, _ = find_peaks(signal, height=threshold)
    
    # Filter peaks that are too close to each other.
    filtered_peaks = []
    for peak in peaks:
        if len(filtered_peaks) == 0 or peak - filtered_peaks[-1] >= min_distance:
            filtered_peaks.append(peak)
    
    return np.array(filtered_peaks)

def extract_windows_around_beats(data, beat_positions, window_size):
    """Extract windows centered around beat positions."""
    windows = []
    valid_positions = []
    
    for beat_pos in beat_positions:
        start = max(0, beat_pos - window_size // 2)
        end = min(data.shape[-1], beat_pos + window_size // 2)
        
        if end - start == window_size:
            windows.append(data[..., start:end])
            valid_positions.append(beat_pos)
    
    return np.array(windows) if windows else None, valid_positions

def extract_non_beat_windows(data, beat_positions, window_size, min_distance=100):
    """Extract non-beat windows while avoiding overlap with beat positions."""
    windows = []
    
    for i in range(0, data.shape[-1] - window_size, window_size + min_distance):
        # Check whether the window overlaps with any beat position.
        is_near_beat = any(abs(beat_pos - i) < min_distance for beat_pos in beat_positions)
        
        if not is_near_beat:
            windows.append(data[..., i:i + window_size])
    
    return np.array(windows) if windows else None

# ============================================================================
# Main analysis function
# ============================================================================

def analyze_beta_stimulus_coupling(motor_state, target_output, pattern, target_interval):
    """
    Test whether Motor Layer beta activity is coupled with the input rhythm.
    
    Returns:
        dict: All analysis results.
    """
    
    print("\n" + "="*80)
    print(f"ANALYSIS: β Activity Coupling with Input Rhythm")
    print(f"Pattern: {pattern}, Interval: {target_interval * DS}ms")
    print("="*80)
    
    # Extract data.
    neural_data = motor_state.T[:N_NEURONS, :].detach().cpu().numpy()
    target_signal = target_output.squeeze().detach().cpu().numpy()
    neural_data_mean = np.mean(neural_data, axis=0)
    
    print(f"\nData loaded:")
    print(f"  Neural data shape: {neural_data.shape}")
    print(f"  Target signal shape: {target_signal.shape}")
    
    # ========================================================================
    # Method 1: global power spectral density analysis.
    # ========================================================================
    print("\n" + "-"*80)
    print("[Method 1] Global Power Spectral Density Analysis")
    print("-"*80)
    
    # Motor Layer PSD
    freqs_motor, psd_motor = welch(neural_data_mean, fs=SAMPLING_RATE, nperseg=2048)
    
    # Target signal PSD
    freqs_target, psd_target = welch(target_signal, fs=SAMPLING_RATE, nperseg=2048)
    
    # Random baseline PSD
    random_baseline = np.random.randn(N_NEURONS, neural_data.shape[1])
    random_baseline_mean = np.mean(random_baseline, axis=0)
    freqs_random, psd_random = welch(random_baseline_mean, fs=SAMPLING_RATE, nperseg=2048)
    
    # Calculate power in each frequency band.
    motor_delta = calculate_band_power(neural_data_mean, freqs_motor, psd_motor, DELTA_BAND)
    motor_theta = calculate_band_power(neural_data_mean, freqs_motor, psd_motor, THETA_BAND)
    motor_beta = calculate_band_power(neural_data_mean, freqs_motor, psd_motor, BETA_BAND)
    
    random_delta = calculate_band_power(random_baseline_mean, freqs_random, psd_random, DELTA_BAND)
    random_theta = calculate_band_power(random_baseline_mean, freqs_random, psd_random, THETA_BAND)
    random_beta = calculate_band_power(random_baseline_mean, freqs_random, psd_random, BETA_BAND)
    
    print(f"\nMotor Layer Power:")
    print(f"  Delta (1-4 Hz):   {motor_delta:.4e}")
    print(f"  Theta (4-8 Hz):   {motor_theta:.4e}")
    print(f"  Beta (13-30 Hz):  {motor_beta:.4e}")
    
    print(f"\nRandom Baseline Power:")
    print(f"  Delta (1-4 Hz):   {random_delta:.4e}")
    print(f"  Theta (4-8 Hz):   {random_theta:.4e}")
    print(f"  Beta (13-30 Hz):  {random_beta:.4e}")
    
    beta_vs_random = motor_beta / random_beta if random_beta > 0 else np.inf
    print(f"\nMotor Layer β / Random β: {beta_vs_random:.4f}x")
    
    if beta_vs_random > 10:
        beta_status_1 = "✓ STRONG: Motor Layer has genuine β activity (>10x baseline)"
    elif beta_vs_random > 2:
        beta_status_1 = "⚠ MODERATE: Motor Layer has some β activity (2-10x baseline)"
    else:
        beta_status_1 = "✗ WEAK: Motor Layer β is comparable to random noise"
    print(f"  Status: {beta_status_1}")
    
    # ========================================================================
    # Method 2: beat-locked beta analysis.
    # ========================================================================
    print("\n" + "-"*80)
    print("[Method 2] Beat-Locked β Analysis")
    print("-"*80)
    
    # Find beat positions.
    beat_peaks = find_beat_peaks(target_signal, threshold=30, min_distance=30)
    print(f"\nFound {len(beat_peaks)} beat peaks in target signal")
    
    window_size = int(target_interval * 1.5)
    print(f"Window size around beats: {window_size} samples")
    
    # Extract windows around beats.
    beat_windows, beat_positions = extract_windows_around_beats(
        neural_data_mean, beat_peaks, window_size
    )
    non_beat_windows = extract_non_beat_windows(
        neural_data_mean, beat_peaks, window_size
    )
    
    if beat_windows is None or non_beat_windows is None:
        print("⚠ Not enough windows for beat-locked analysis")
        beat_beta_mean = 0
        non_beat_beta_mean = 0
        beat_ratio = 1
    else:
        # Calculate beta power at beat positions.
        beat_beta_powers = []
        for window in beat_windows:
            freqs, psd = welch(window, fs=SAMPLING_RATE, nperseg=256)
            beta_power = calculate_band_power(window, freqs, psd, BETA_BAND)
            beat_beta_powers.append(beta_power)
        
        # Calculate beta power at non-beat positions.
        non_beat_beta_powers = []
        for window in non_beat_windows:
            freqs, psd = welch(window, fs=SAMPLING_RATE, nperseg=256)
            beta_power = calculate_band_power(window, freqs, psd, BETA_BAND)
            non_beat_beta_powers.append(beta_power)
        
        beat_beta_mean = np.mean(beat_beta_powers)
        non_beat_beta_mean = np.mean(non_beat_beta_powers)
        beat_ratio = beat_beta_mean / non_beat_beta_mean if non_beat_beta_mean > 0 else np.inf
        
        print(f"\nβ Power at BEAT positions:      {beat_beta_mean:.4e}")
        print(f"β Power at NON-BEAT positions:  {non_beat_beta_mean:.4e}")
        print(f"Beat/Non-beat ratio:           {beat_ratio:.4f}x")
        
        if beat_ratio > 2.0:
            beta_status_2 = "✓ STRONG: β activity is BEAT-LOCKED"
        elif beat_ratio > 1.2:
            beta_status_2 = "⚠ WEAK: Some beat-locking observed"
        else:
            beta_status_2 = "✗ NO: β activity is NOT rhythm-related"
        print(f"  Status: {beta_status_2}")
    
    # ========================================================================
    # Method 3: time-series correlation analysis.
    # ========================================================================
    print("\n" + "-"*80)
    print("[Method 3] Time-Series Correlation Analysis")
    print("-"*80)
    
    # Extract the beta-band signal.
    sos = butter(4, BETA_BAND, 'bp', fs=SAMPLING_RATE, output='sos')
    beta_filtered = sosfilt(sos, neural_data_mean)
    beta_envelope = np.abs(hilbert(beta_filtered))
    
    # Normalize to the same length.
    min_len = min(len(target_signal), len(beta_envelope))
    target_norm = (target_signal[:min_len] - np.mean(target_signal[:min_len])) / np.std(target_signal[:min_len])
    beta_norm = (beta_envelope[:min_len] - np.mean(beta_envelope[:min_len])) / np.std(beta_envelope[:min_len])
    
    correlation, p_value = pearsonr(target_norm, beta_norm)
    
    print(f"\nCorrelation (Target vs Motor β envelope): {correlation:.4f}")
    print(f"P-value: {p_value:.4e}")
    
    if abs(correlation) > 0.4:
        beta_status_3 = "✓ STRONG: High correlation with input rhythm"
    elif abs(correlation) > 0.2:
        beta_status_3 = "⚠ WEAK: Moderate correlation with input rhythm"
    else:
        beta_status_3 = "✗ NO: β activity is uncorrelated with input"
    print(f"  Status: {beta_status_3}")
    
    # ========================================================================
    # Peak frequency analysis.
    # ========================================================================
    print("\n" + "-"*80)
    print("[Method 4] Peak Frequency Analysis")
    print("-"*80)
    
    # Motor Layer peak frequency.
    motor_peak_idx = np.argmax(psd_motor[(freqs_motor > 1) & (freqs_motor < 30)])
    motor_peak_freqs = freqs_motor[(freqs_motor > 1) & (freqs_motor < 30)]
    motor_peak_freq = motor_peak_freqs[motor_peak_idx]
    
    # Target signal peak frequency.
    target_peak_idx = np.argmax(psd_target[(freqs_target > 0.5) & (freqs_target < 10)])
    target_peak_freqs = freqs_target[(freqs_target > 0.5) & (freqs_target < 10)]
    target_peak_freq = target_peak_freqs[target_peak_idx]
    
    print(f"\nTarget signal peak frequency:  {target_peak_freq:.2f} Hz")
    print(f"Motor Layer peak frequency:    {motor_peak_freq:.2f} Hz")
    print(f"β band peak frequency:         ", end="")
    
    beta_idx = (freqs_motor > BETA_BAND[0]) & (freqs_motor < BETA_BAND[1])
    if np.any(beta_idx):
        beta_peak_freq = freqs_motor[np.argmax(psd_motor[beta_idx])]
        print(f"{beta_peak_freq:.2f} Hz")
    else:
        print("N/A")
    
    # ========================================================================
    # Summary conclusion.
    # ========================================================================
    print("\n" + "="*80)
    print("SUMMARY OF FINDINGS")
    print("="*80)
    print(f"\n1. Global PSD Analysis:")
    print(f"   {beta_status_1}")
    print(f"\n2. Beat-Locked β Analysis:")
    print(f"   {beta_status_2}")
    print(f"\n3. Time-Series Correlation:")
    print(f"   {beta_status_3}")
    
    # Overall judgment.
    print("\n" + "="*80)
    print("OVERALL CONCLUSION")
    print("="*80)
    
    all_strong = (beta_vs_random > 2) and (beat_ratio > 1.2) and (abs(correlation) > 0.2)
    all_weak = (beta_vs_random < 2) and (beat_ratio < 1.2) and (abs(correlation) < 0.2)
    
    if all_strong:
        print("\n✓ STRONG EVIDENCE: Motor Layer generates genuine β activity")
        print("  coupled with the input rhythm. The β activity is stimulus-locked.")
        conclusion = "GENUINE_BETA"
    elif all_weak:
        print("\n✗ WEAK EVIDENCE: Motor Layer β activity is comparable to")
        print("  random noise and NOT coupled with input rhythm.")
        print("  Figures 8-9 likely show Hilbert transform artifacts.")
        conclusion = "ARTIFACT"
    else:
        print("\n⚠ MIXED EVIDENCE: Results are inconclusive.")
        print("  Further investigation needed.")
        conclusion = "INCONCLUSIVE"
    
    print("\n" + "="*80)
    
    return {
        'pattern': pattern,
        'interval': target_interval,
        'motor_beta': motor_beta,
        'random_beta': random_beta,
        'beta_vs_random': beta_vs_random,
        'beat_beta': beat_beta_mean,
        'non_beat_beta': non_beat_beta_mean,
        'beat_ratio': beat_ratio,
        'correlation': correlation,
        'p_value': p_value,
        'motor_peak_freq': motor_peak_freq,
        'target_peak_freq': target_peak_freq,
        'conclusion': conclusion,
        'freqs_motor': freqs_motor,
        'psd_motor': psd_motor,
        'freqs_target': freqs_target,
        'psd_target': psd_target,
        'freqs_random': freqs_random,
        'psd_random': psd_random,
        'target_signal': target_signal,
        'beta_envelope': beta_envelope,
        'neural_data_mean': neural_data_mean
    }

# ============================================================================
# Plotting functions
# ============================================================================

def plot_analysis_results(results, save_path):
    """Plot the analysis results."""
    
    pattern = results['pattern']
    interval = results['interval']
    
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # Subplot 1: global PSD comparison.
    ax = fig.add_subplot(gs[0, :])
    ax.semilogy(results['freqs_motor'], results['psd_motor'], 
                linewidth=2, label='Motor Layer', color='#D35B4D')
    ax.semilogy(results['freqs_random'], results['psd_random'] * 10, 
                linewidth=2, label='Random Baseline (×10)', color='#5CAAD7', alpha=0.7)
    ax.axvspan(DELTA_BAND[0], DELTA_BAND[1], alpha=0.2, color='blue', label='Delta')
    ax.axvspan(THETA_BAND[0], THETA_BAND[1], alpha=0.2, color='green', label='Theta')
    ax.axvspan(BETA_BAND[0], BETA_BAND[1], alpha=0.2, color='red', label='Beta')
    ax.set_xlabel('Frequency (Hz)', fontsize=12)
    ax.set_ylabel('Power (V²/Hz)', fontsize=12)
    ax.set_title(f'Power Spectral Density: {pattern} @ {int(interval*DS)}ms', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0, 50])
    
    # Subplot 2: frequency-band power comparison.
    ax = fig.add_subplot(gs[1, 0])
    bands = ['Delta', 'Theta', 'Beta']
    motor_powers = [results['motor_beta'] if b == 'Beta' else 0, 0, 0]  # Simplified display
    motor_powers = [
        calculate_band_power(results['neural_data_mean'], results['freqs_motor'], 
                           results['psd_motor'], DELTA_BAND),
        calculate_band_power(results['neural_data_mean'], results['freqs_motor'], 
                           results['psd_motor'], THETA_BAND),
        results['motor_beta']
    ]
    random_powers = [
        calculate_band_power(results['neural_data_mean'], results['freqs_random'], 
                           results['psd_random'], DELTA_BAND),
        calculate_band_power(results['neural_data_mean'], results['freqs_random'], 
                           results['psd_random'], THETA_BAND),
        results['random_beta']
    ]
    
    x = np.arange(len(bands))
    width = 0.35
    ax.bar(x - width/2, motor_powers, width, label='Motor Layer', color='#D35B4D', alpha=0.7)
    ax.bar(x + width/2, random_powers, width, label='Random Baseline', color='#5CAAD7', alpha=0.7)
    ax.set_ylabel('Power (V²/Hz)', fontsize=11)
    ax.set_title('Band Power Comparison', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(bands)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_yscale('log')
    
    # Subplot 3: beat-locked ratio.
    ax = fig.add_subplot(gs[1, 1])
    categories = ['Beat\nPositions', 'Non-Beat\nPositions']
    values = [results['beat_beta'], results['non_beat_beta']]
    colors_beat = ['#D35B4D', '#E8B547']
    bars = ax.bar(categories, values, color=colors_beat, alpha=0.7)
    ax.set_ylabel('β Power (13-30 Hz)', fontsize=11)
    ax.set_title(f'Beat-Locked Analysis\nRatio: {results["beat_ratio"]:.2f}x', 
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.2e}', ha='center', va='bottom', fontsize=9)
    
    # Subplot 4: time-series alignment.
    ax = fig.add_subplot(gs[2, :])
    time_samples = min(3000, len(results['target_signal']))
    time_axis = np.arange(time_samples) / SAMPLING_RATE
    
    ax_target = ax
    ax_target.plot(time_axis, results['target_signal'][:time_samples], 
                   linewidth=2, label='Target Signal', color='#01844F')
    ax_target.set_ylabel('Target Signal', color='#01844F', fontsize=11)
    ax_target.tick_params(axis='y', labelcolor='#01844F')
    ax_target.grid(True, alpha=0.3)
    
    ax_beta = ax_target.twinx()
    ax_beta.plot(time_axis, results['beta_envelope'][:time_samples], 
                linewidth=2, label='Motor Layer β Envelope', color='#D35B4D', alpha=0.7)
    ax_beta.set_ylabel('β Envelope', color='#D35B4D', fontsize=11)
    ax_beta.tick_params(axis='y', labelcolor='#D35B4D')
    
    ax_target.set_xlabel('Time (s)', fontsize=11)
    ax_target.set_title(f'Time-Series Alignment\nCorrelation: {results["correlation"]:.4f}', 
                        fontsize=12, fontweight='bold')
    
    # Add legend.
    lines1, labels1 = ax_target.get_legend_handles_labels()
    lines2, labels2 = ax_beta.get_legend_handles_labels()
    ax_target.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=10)
    
    # Overall title and conclusion.
    conclusion_text = {
        'GENUINE_BETA': '✓ STRONG EVIDENCE: Genuine β activity coupled with input rhythm',
        'ARTIFACT': '✗ WEAK EVIDENCE: β activity is likely Hilbert transform artifact',
        'INCONCLUSIVE': '⚠ MIXED EVIDENCE: Results are inconclusive'
    }
    
    fig.suptitle(f'Motor Layer β Analysis: {pattern} @ {int(interval*DS)}ms\n{conclusion_text[results["conclusion"]]}',
                 fontsize=16, fontweight='bold', y=0.995)
    
    plt.savefig(f'{save_path}/beta_analysis_{pattern}_{interval}.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Figure saved: {save_path}/beta_analysis_{pattern}_{interval}.png")
    plt.show()

# ============================================================================
# Main program
# ============================================================================

def main():
    """Run the analysis."""
    
    print("\n" + "="*80)
    print("INDEPENDENT TEST: Motor Layer β Activity Analysis")
    print("="*80)
    
    all_results = []
    
    # Iterate over all test patterns.
    for pattern in TEST_PATTERNS:
        for interval in TEST_INTERVALS:
            try:
                # Load data.
                print(f"\n\nLoading data for {pattern} @ {interval*DS}ms...")
                
                target_file = f'{SAVE_PATH_EEG}/target_output({pattern})_{interval}.pt'
                motor_file = f'{SAVE_PATH_EEG}/motor_states({pattern})_{interval}.pt'
                
                target_output = torch.load(target_file)
                motor_state = torch.load(motor_file)
                
                # Run analysis.
                results = analyze_beta_stimulus_coupling(
                    motor_state=motor_state,
                    target_output=target_output,
                    pattern=pattern,
                    target_interval=interval
                )
                
                all_results.append(results)
                
                # Plot results.
                plot_analysis_results(results, SAVE_PATH_FIGURE)
                
            except FileNotFoundError as e:
                print(f"⚠ File not found: {e}")
                print(f"  Expected: {target_file} or {motor_file}")
                continue
            except Exception as e:
                print(f"✗ Error processing {pattern} @ {interval}ms: {e}")
                continue
    
    # ========================================================================
    # Generate summary table.
    # ========================================================================
    
    if all_results:
        print("\n\n" + "="*80)
        print("SUMMARY TABLE")
        print("="*80)
        
        summary_data = []
        for r in all_results:
            summary_data.append({
                'Pattern': r['pattern'],
                'Interval (ms)': int(r['interval'] * DS),
                'β vs Random (x)': f"{r['beta_vs_random']:.2f}",
                'Beat Ratio (x)': f"{r['beat_ratio']:.2f}",
                'Correlation': f"{r['correlation']:.4f}",
                'Conclusion': r['conclusion']
            })
        
        summary_df = pd.DataFrame(summary_data)
        print("\n" + summary_df.to_string(index=False))
        
        # Save as CSV.
        csv_path = f'{SAVE_PATH_FIGURE}/beta_analysis_summary.csv'
        summary_df.to_csv(csv_path, index=False)
        print(f"\n✓ Summary saved: {csv_path}")
        
        # Final conclusion.
        print("\n" + "="*80)
        print("FINAL CONCLUSION")
        print("="*80)
        
        conclusions = [r['conclusion'] for r in all_results]
        genuine_count = conclusions.count('GENUINE_BETA')
        artifact_count = conclusions.count('ARTIFACT')
        inconclusive_count = conclusions.count('INCONCLUSIVE')
        
        print(f"\nResults across {len(all_results)} tests:")
        print(f"  ✓ Genuine β activity:  {genuine_count}")
        print(f"  ✗ Likely artifacts:    {artifact_count}")
        print(f"  ⚠ Inconclusive:        {inconclusive_count}")
        
        if artifact_count > genuine_count:
            print("\n→ RECOMMENDATION: Figures 8-9 likely show Hilbert transform artifacts.")
            print("  Consider removing β-related claims from the paper.")
        elif genuine_count > artifact_count:
            print("\n→ RECOMMENDATION: Strong evidence for genuine β activity.")
            print("  Figures 8-9 can be kept with proper interpretation.")
        else:
            print("\n→ RECOMMENDATION: Mixed results. Need more investigation.")
    
    print("\n" + "="*80)
    print("Test completed!")
    print("="*80 + "\n")

if __name__ == '__main__':
    main()

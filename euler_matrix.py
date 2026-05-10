import torch

def generate_tatum_char(tatum_peak_lst, pattern_peak_lst):
    tatum_len = len(tatum_peak_lst)  # The length of the tatum_peak_lst determines the size of the output char tensor
    char = torch.zeros(tatum_len, dtype=torch.int64)  # Initialize char with zeros of the same length as tatum_peak_lst

    tatum_peaks_tensor = torch.tensor(tatum_peak_lst, dtype=torch.float32)
    pattern_peaks_tensor = torch.tensor(pattern_peak_lst, dtype=torch.float32)

    # Step 1: Set '1' for each index in tatum_peak_lst
    char[:] = 1

    # Step 2: Find the closest beat in tatum_peak_lst for each beat in pattern_peak_lst
    closest_peaks = []
    for pattern_peak in pattern_peaks_tensor:
        # Calculate the distance between each pattern peak and tatum peaks
        distances = torch.abs(tatum_peaks_tensor - pattern_peak)
        closest_index = torch.argmin(distances)
        closest_peaks.append(closest_index.item())

    # Step 3: Modify 'char' tensor, keeping '1' only for closest peaks, set the rest to '0'
    final_char = torch.zeros(tatum_len, dtype=torch.int64)  # Initialize with '0'
    for idx in closest_peaks:
        final_char[idx] = 1  # Set '1' for the closest peaks

    return final_char

# Example Usage
tatum_peak_lst = [0, 5, 10, 15, 20,  99]  # Example tatum peaks (as positions or indices)
pattern_peak_lst = [3, 13, 17, 100]       # Example pattern peaks (values)

result_char = generate_tatum_char(tatum_peak_lst, pattern_peak_lst)
char_string = ''.join(map(str, result_char.tolist()))
print(char_string)

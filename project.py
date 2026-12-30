import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile

fs, data = wavfile.read("project_sample.wav")

if len(data.shape) == 2:
    data = data.mean(axis=1)

data = data.astype(np.float32)

start_time = 10  
duration = 3

start_idx = int(start_time * fs)
end_idx = int((start_time + duration) * fs)

clip = data[start_idx:end_idx]

def get_fft_magnitude(signal):
    
    fft_result = np.fft.fft(signal)
    
    half_length = len(signal) // 2
    magnitude = np.abs(fft_result[:half_length])
    return magnitude

clip_fft = get_fft_magnitude(clip)
clip_norm = np.linalg.norm(clip_fft)

window_length = len(clip)
step_size = int(fs * 0.1)

scores = []
time_indices = []

for i in range(0, len(data) - window_length, step_size):
    window_segment = data[i:i+window_length]
    
    window_fft = get_fft_magnitude(window_segment)
    window_norm = np.linalg.norm(window_fft)
    
    if window_norm == 0:
        score = 0
    else:
        score = np.dot(window_fft, clip_fft) / (window_norm * clip_norm) 
        
    scores.append(score)
    time_indices.append(i / fs)
    
    
best_match_idx = np.argmax(scores)
best_score = scores[best_match_idx]

detected_time = time_indices[best_match_idx]

print(f"Sampling frequency: {fs} Hz")
print(f"Original clip position: {start_time} s") 
print(f"Detected position: {detected_time} s")
print(f"Best similarity score: {best_score}")

full_signal_length = len(data) / fs
clip_time_length = len(clip) / fs

print(f"Length of full signal: {full_signal_length:.2f} s") # 
print(f"Clip length: {clip_time_length:.2f} s") # 

plt.figure(figsize=(12, 18))

plt.subplot(5, 1, 1)
time_axis_full = np.arange(len(data)) / fs
plt.plot(time_axis_full, data)
plt.title("Full Signal (Time Domain)")
plt.xlabel("Time [s]")
plt.ylabel("Amplitude")

plt.subplot(5, 1, 2)
time_axis_clip = np.arange(len(clip)) / fs
plt.plot(time_axis_clip, clip, color='orange')
plt.title("Query Clip (Time Domain)")
plt.xlabel("Time [s]")
plt.ylabel("Amplitude")

plt.subplot(5, 1, 3)
freq_axis = np.linspace(0, fs/2, len(clip_fft))
plt.plot(freq_axis, clip_fft, color='purple')
plt.title("Query Clip (Frequency Domain)")
plt.xlabel("Frequency [Hz]")
plt.ylabel("Magnitude")

plt.subplot(5, 1, 4)
plt.plot(time_indices, scores, label="Similarity Score")
plt.axvline(x=start_time, color='green', linestyle='--', label="Actual Position", linewidth=2) 
plt.axvline(x=detected_time, color='red', linestyle=':', label="Detected Position", linewidth=2) 
plt.title("Similarity Score vs. Time")
plt.xlabel("Time [s]")
plt.ylabel("Score")
plt.legend()

plt.subplot(5, 1, 5)
detected_start_idx = int(detected_time * fs)
detected_segment = data[detected_start_idx : detected_start_idx + window_length]

plt.plot(time_axis_clip, clip, label="Original Clip", alpha=0.7, color='orange')
plt.plot(time_axis_clip, detected_segment, label="Detected Segment", alpha=0.7, linestyle='--')
plt.title("Original Clip vs. Detected Segment")
plt.xlabel("Time [s]")
plt.ylabel("Amplitude")
plt.legend()

plt.tight_layout()
plt.show()
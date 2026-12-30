"""Portfolio edition of the COMM 401 sliding-window experiment."""
import argparse
import numpy as np
from scipy.io import wavfile

def mono(data):
    data = np.asarray(data, dtype=float)
    if data.ndim == 2:
        data = data.mean(axis=1)
    if data.ndim != 1 or not np.isfinite(data).all():
        raise ValueError("Expected finite mono or multichannel audio")
    return data

def read(path):
    fs, x = wavfile.read(path)
    if x.dtype == np.uint8:
        x = x.astype(float) - 128
    return fs, mono(x)

def locate(x, query, fs, step=0.1):
    x, query = mono(x), mono(query)
    hop = round(fs * step)
    n = len(query)
    if not 0 < n <= len(x) or hop < 1:
        raise ValueError("Check query length and hop size")
    ref = np.abs(np.fft.rfft(query))
    scale = np.linalg.norm(ref)
    if scale == 0:
        raise ValueError("Silent query")
    ref /= scale
    starts = np.arange(0, len(x)-n+1, hop)
    scores = np.zeros(len(starts))
    for k, i in enumerate(starts):
        spec = np.abs(np.fft.rfft(x[i:i+n]))
        norm = np.linalg.norm(spec)
        if norm:
            scores[k] = np.clip(np.sum(spec * ref) / norm, 0, 1)
    if not scores.any():
        raise ValueError("No positive similarity in the scanned windows")
    return int(starts[scores.argmax()]), starts/fs, scores

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('recording', nargs='?')
    p.add_argument('--query', help='Separate WAV with the same sample rate')
    p.add_argument('--start', type=float, default=10)
    p.add_argument('--duration', type=float, default=3)
    p.add_argument('--step', type=float, default=.1)
    p.add_argument('--save', help='Save plots instead of opening a window')
    args = p.parse_args()
    if args.recording:
        fs, x = read(args.recording)
    else:
        if args.query:
            p.error('Supply a recording with --query')
        print('Synthetic noise demo')
        fs = 8000
        x = np.random.default_rng(401).normal(size=30*fs)
    if args.query:
        rate, q = read(args.query)
        if rate != fs:
            p.error('Sample rates must match')
    else:
        a, n = round(fs*args.start), round(fs*args.duration)
        if a < 0 or n <= 0 or a+n > len(x):
            p.error('Clip must fit inside the recording')
        q = x[a:a+n]
    best, times, scores = locate(x, q, fs, args.step)
    print(f'{fs} Hz | Recording {len(x)/fs:.3f} s | Query {len(q)/fs:.3f} s')
    print(f'Best start {best/fs:.3f} s | Cosine similarity {scores.max():.6f}')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(5, 1, figsize=(11,12), layout='constrained')
    t = np.arange(len(q))/fs
    ax[0].plot(np.arange(len(x))/fs,x)
    ax[0].axvspan(best/fs,(best+len(q))/fs,color='orange',alpha=.4)
    ax[1].plot(t,q,color='darkorange')
    ax[2].plot(np.fft.rfftfreq(len(q),1/fs),abs(np.fft.rfft(q)),color='purple')
    ax[3].plot(times,scores)
    ax[3].axvline(best/fs,color='red',ls=':',label='Detected')
    if not args.query:
        ax[3].axvline(a/fs,color='green',ls='--',label='Known',alpha=.65)
    ax[3].legend()
    ax[4].plot(t,q,label='Query')
    ax[4].plot(t,x[best:best+len(q)],'--',label='Detected')
    ax[4].legend()
    for i,title in enumerate(['Recording and match','Query','Query spectrum','Cosine similarity','Waveform comparison']):
        ax[i].set(title=title,xlabel=['Time (s)','Time (s)','Frequency (Hz)','Window start (s)','Time (s)'][i],ylabel={2:'Magnitude',3:'Score'}.get(i,'Amplitude'))
    if args.save:
        fig.savefig(args.save)
    else:
        plt.show()

if __name__ == '__main__':
    main()

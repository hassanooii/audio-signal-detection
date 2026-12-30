# Audio Signal Detection & Analysis

<img src="docs/cover.png" width="340" alt="Illustration of a highlighted audio clip">

Find where a short clip starts in a longer recording by comparing FFT magnitude spectra. A three-person Signals and Systems Theory project at the German University in Cairo (COMM 401).

## Lab result

We extracted a three-second clip at 10 seconds from a 30-second WAV recording. We averaged stereo channels, calculated the magnitude spectrum of the query and compared it with three-second windows spaced 100 ms apart. The highest cosine similarity occurred at the original start time.

![Original lab plots showing the recording, query, spectrum, similarity peak and waveform comparison](docs/results.png)

This experiment checks localization within the same recording. It does not establish an accuracy rate for other recordings. Similar spectra can occur at multiple positions, and the search only evaluates positions on its time grid.

## Try the portfolio edition

Run from the repository root in a Python 3.10+ environment.

```sh
python -m pip install -r requirements.txt
python match.py --save demo.png
python -m unittest
```

The demo generates deterministic noise in memory. Expect a match at 10.000 seconds with similarity 1.000000. This is a separate synthetic example. Omit the save option to open the plots.

### Use your own WAV files

```sh
python match.py recording.wav --start 10 --duration 3 --step 0.1
python match.py recording.wav --query clip.wav --save result.png
```

Both files must share a sample rate. A separate query always returns the highest-scoring positive match, even if the clip is absent. Review the score curve before interpreting it.

## Source and scope

- [Original team script](original/project.py) expects project_sample.wav in the working directory. The lab recording is not distributed.
- [Portfolio script](match.py) adds a command-line interface, separate queries, a synthetic demo and input checks. It uses a real FFT including the final frequency bin and includes the last aligned search window.
- [Tests](test_match.py) cover gain scaling at the last window, stereo input, silent queries and invalid lengths.

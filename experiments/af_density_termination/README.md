# AF density and episode termination

Run `bash run_experiments.sh` with NumPy, pandas, PyArrow, SciPy, Matplotlib, statsmodels, WFDB, h5py and pypdf available. The initial implementation reads the frozen ENTRENCH-AF ledgers without modifying them. It uses the existing continuous interval implementation of Charitos density. Unknown rhythm makes primary density undefined, while elapsed observation time stays intact.

This is the initial descriptive and eligibility pass. See the tables for the available calculations. Initial association models and a blinded waveform packet are available. Clinician adjudication and the remaining protocol analyses are pending.

Run `python archive_run.py` after the pipeline completes to make a checksummed local snapshot. The archive contains the restricted internal review key. Share the blinded PDF and blank form for clinical review.

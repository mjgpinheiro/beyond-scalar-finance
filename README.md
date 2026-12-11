# Beyond Scalar Finance

This repository reproduces the synthetic interbank-network experiment in
*Beyond Scalar Finance: Information Loss, Hidden Market States, and
Multidimensional Representations in Econophysics*.

## Reproduce the experiment

With Python 3.12, create and activate a virtual environment, then run:

```sh
python -m pip install -r requirements.txt
python supplementary/sim.py
```

The script generates 8,000 synthetic networks with 20 banks using the fixed
NumPy seed 20261127. It estimates the worst cascade from a single initial
default, then fits classifiers on the first 4,000 networks and evaluates them
on the remaining 4,000. It prints cascade frequencies, exposure totals, test
entropy, held-out information lower bounds in bits, and classification
accuracy for the four representations. The experiment requires no external data.

`reference-output.txt` records a run with Python 3.12.16 and the versions
in `requirements.txt`. The held-out information bounds for the strength
vectors and the full exposure matrix are 0.821 and 0.835 bits in this run.

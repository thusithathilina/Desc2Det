# AutoEncoder
This folder contains the artefacts for running AutoEncoder model for the detection of Blind DoS Attack

## How to Run
1. Install all the dependecies (torch, pandas, numpy, numpy, scikit-learn)
2. Then run like a normal python script e.g. `python3 ae_unorder_blinddos.py`
3. This will create 10 AutoEncoder models for each window size (1 to 10)
4. Then it will use those models and evaluate the detection performance with the full dataset and output the performance

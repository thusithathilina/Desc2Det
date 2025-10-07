# Description to Detection
This folder contains the artefacts for generating attack description from LLM and then use the generated descriptions for the detection of Blind DoS Attack

## How to Run
1. Replace `<HF TOKEN>` in description_gen.py file with the huggingface access token. Note that this access token must be subscribe to Llama-3.1-8B-Instruct and other 5 models specified in the file.
2. Install all the dependecies (vLLM, transformers, torch, pandas, numpy, numpy, scikit-learn)
3. Then run like a normal python script e.g. `python3 description_gen.py`
4. This will create a attack_description.csv file which contains the generated attack descriptions
5. Replace `<HF TOKEN>` in desc2det.py file with the huggingface access token. Note that this access token must be subscribe to Llama-3.1-8B-Instruct.
6. Then run the desc2det.py file, which will use those generated descriptions as attack description e.g. `python3 desc2det.py`


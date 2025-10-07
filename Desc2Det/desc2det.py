import os
os.environ['HF_TOKEN'] = '<HF TOKEN>'

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import torch
import pandas as pd
import numpy as np
import random
import time
import sys
import datetime
from sklearn.metrics import confusion_matrix

model_name = "meta-llama/Llama-3.1-8B-Instruct"
data = pd.read_csv('../data/blinddos_unorder.csv', sep=";", names=["RNTI", "TMSI", "Message", "Label"], header=0)
descriptions_df = pd.read_csv('attack_descriptions.csv', sep=",", names=["Index", "Model", "Descripton"], header=0)

def window_to_text(win):
    sequence = "\n".join([
        f"{entry['Message']} with RNTI {entry['RNTI']}, and TMSI {entry['TMSI']} ({'Message from previous sequence' if len(win) > 1 and i < len(win) - 1 else 'New message'})"
        for i, entry in enumerate(win)
    ])
    return sequence

def construct_prompt_zeroshot_unordered_with_prev_message_llmgen(sequence, prev_msg, description):
    messages = []
    messages.append(
        {
            "role": "system",
            "content": f"""You are an expert anomaly detecting assistant in the 5G context. 
You know about the Blind DoS attack, where {description}.
You are given a set of messages between a gNB and multiple UEs in chronological order.
Based on the understanding of the given attack, you will need to determine whether the following message sequence contains a Blind DoS attack or not.
Remember, you must either say 'Normal' or 'Anomalous' without any explanation."""
        }
    )
    if prev_msg != "":
        messages.append(
            {
                "role": "user",
                "content": f"Previous message: {prev_msg}"
            }
        )
    if "mistralai" in model_name and messages[-1]["role"] == "user":
        messages[-1]["content"] += "\n" + sequence
    else:
        messages.append(
            {
                "role": "user",
                "content": f"{sequence}"
            }
        )
    return messages


def create_windows(sequences, size):
    processed_windows = []
    for i in range(len(sequences) - size + 1):
        current_window = sequences[i:i + size]
        processed_windows.append(current_window)
    return processed_windows

descriptions = descriptions_df['Descripton']
j = 0
normal = "Normal"
anomalous = "Anomalous"
            
for description in descriptions:
    for win_size in range(1,2):
        results = {}
        max_length = 0
        window_size = win_size
        test_windows = create_windows(data, window_size)

        accuracy = []
        episodes = []
        llm = LLM(model=model_name)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        sampling_params = SamplingParams(temperature=0, top_p=1, max_tokens=1000)

        i=0
        actual = []
        predict = []
        times = []
        messages = []
        gen_text = []
        prev_message = None
        prev_messages = {}

        for window in test_windows:
            i += 1
            start_time = time.time()
            window_dct = window.to_dict(orient="records")
            window_text = window_to_text(window_dct)

            tmsi_value = window.iloc[-1,1]
            if tmsi_value in prev_messages:
                prev_message = prev_messages[tmsi_value]
            else:
                prev_message = ""
            prev_messages[tmsi_value] = window_text.split("\n")[-1]

            custom_prompt = construct_prompt_zeroshot_unordered_with_prev_message_llmgen(window_text, prev_message, description) #unordered + zero-shot + prev message + llm gen desc
            full_prompts = [tokenizer.apply_chat_template(custom_prompt, tokenize=False, add_generation_prompt=True)]
            
            target = 1 if any(window['Label']) else 0

            p = {"prompt":full_prompts, "Label": target}

            output = llm.generate(p['prompt'], sampling_params)[0]
            actual_prompt = output.prompt
            generated_text = output.outputs[0].text.strip()
            gen_text.append(generated_text)
            answer = generated_text
            prev_message = window_text
            
            if anomalous.lower() in answer.lower():
                answer = anomalous
                prediction = 1
            elif normal.lower() in answer.lower():
                answer = normal
                prediction = 0
            else:
                accuracy.append(float(correct_count)/i)
                actual.append(target)
                predict.append(np.nan)
                times.append(time.time()-start_time)
                continue

            end_time = time.time()

            times.append(end_time-start_time)
            actual.append(target)
            predict.append(prediction)
            messages.append(window_text)

        if max_length < len(actual):
            max_length = len(actual)

        results[f"Actual"] = actual + [np.nan] * (max_length - len(actual))
        results[f"Predict"] = predict + [np.nan] * (max_length - len(predict))
        results[f"Times"] = times + [np.nan] * (max_length - len(times))
        results[f"GenText"] = gen_text + [np.nan] * (max_length - len(gen_text))
        
        tmp = pd.DataFrame()
        tmp['Actual'] = actual
        tmp['Predict'] = predict
        tmp = tmp.dropna()
        actual = tmp[f"Actual"]
        predict = tmp[f"Predict"]
        tn, fp, fn, tp = confusion_matrix(actual, predict).ravel()
        precision = tp / (tp + fp)
        accuracy = (tp + tn) / len(actual)
        recall = tp / (tp + fn)
        f1 = 2 * (precision * recall) / (precision + recall)
        fpr = fp / (fp + tn)
        fnr = fn / (fn + tp)

        print(f"{accuracy},{precision},{recall},{f1},{fpr},{fnr}")

        del llm
        torch.cuda.empty_cache()
        pd.DataFrame(results).to_csv(f"desc2det_result_{win_size}_{descriptions_df['Model'][j].replace('/', '_')}.csv")
    j += 1

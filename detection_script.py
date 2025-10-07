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

attack_type = "blind"
if len(sys.argv) > 1:
    attack_type = sys.argv[1]

model_name = "meta-llama/Llama-3.1-8B-Instruct"
# model_name = "meta-llama/Llama-3.2-1B-Instruct"
# model_name = "meta-llama/Llama-3.2-3B-Instruct"
# model_name = "Qwen/Qwen2.5-7B-Instruct"
# model_name = "Qwen/Qwen3-4B-Instruct-2507"
# model_name = "meta-llama/Llama-3.2-3B-Instruct"
# model_name = "mistralai/Mistral-7B-Instruct-v0.3"
# model_name = "mistralai/Ministral-8B-Instruct-2410"
# model_name = "microsoft/Phi-3.5-mini-instruct"
# model_name = "microsoft/Phi-4-mini-instruct"
# model_name = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"

attack_type = attack_type.lower()
if attack_type == "blind":
    data = pd.read_csv('data/blinddos_unorder.csv', sep=";", names=["RNTI", "TMSI", "Message", "Label"], header=0)
elif attack_type == "null":
    data = pd.read_csv('data/nullcipher_unorder.csv', sep=";", names=["RNTI", "TMSI", "Message", "Label", "Text"], header=0)
elif attack_type == "ddos":
    data = pd.read_csv('data/downlinkdos_unorder.csv', sep=";", names=["RNTI", "TMSI", "Message", "Label", "Text"], header=0)
elif attack_type == "dimsi":
    data = pd.read_csv('data/dimsi_unorder.csv', sep=";", names=["RNTI", "TMSI", "Message", "Label", "Text"], header=0)
elif attack_type == "hypo":
    data = pd.read_csv('data/blinddos_hypo.csv', sep=";", names=["RNTI", "TMSI", "Message", "Label", "Hypo"], header=0)


def window_to_text(win):
    # sequence = "\n".join([f"{entry['Message']}, {entry['RNTI']}, {entry['TMSI']}" for entry in win])
    # sequence = "\n".join([f"{entry['Message']} with RNTI {entry['RNTI']}, and TMSI {entry['TMSI']}" for entry in win])

    sequence = "\n".join([
        f"{entry['Message']} with RNTI {entry['RNTI']}, and TMSI {entry['TMSI']} ({'Message from previous sequence' if len(win) > 1 and i < len(win) - 1 else 'New message'})"
        for i, entry in enumerate(win)
    ])
    return sequence


def construct_prompt_zeroshot_unordered_with_prev_message(sequence, prev_msg):
    messages = []
    messages.append(
        {
            "role": "system",
            "content": f"""You are an expert anomaly detecting assistant in the 5G context. 
You know about the Blind DoS attack, where the adversary impersonates user equipment (UE) by spoofing the Temporary Mobile Subscriber Identity (TMSI) during the RRC connection establishment phase. Specifically, the attacker sends an RRCSetupRequest to the base station (gNB) using a TMSI value, which is already used to establish a RRC connection by some other UE. The Radio Network Temporary Identifier (RNTI) value must be different from the legitimate UE's RNTI. 
You are given a set of messages between a gNB and multiple UEs in chronological order.
Based on the understanding of the given attack, you will need to determine whether the following message sequence contains a Blind DoS attack or not.
Remember, you must either say 'Normal' or 'Anomalous' without any explanation."""
        }
    )
    if prev_msg != "":
        messages.append(
            {
                "role": "user",
                "content": f"Previous message with same TMSI: {prev_msg}"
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

def construct_prompt_zeroshot_unordered_with_prev_message_short(sequence, prev_msg):
    messages = []
    messages.append(
        {
            "role": "system",
            "content": f"""You are an expert anomaly detecting assistant in the 5G context. 
You know about the Blind DoS attack, where the adversary sends a RRCSetupRequest using a TMSI value of an existing connection and a new RNTI value. 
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

def construct_prompt_zeroshot_unordered_with_prev_message_short_explain(sequence, prev_msg):
    messages = []
    messages.append(
        {
            "role": "system",
            "content": f"""You are an expert anomaly detecting assistant in the 5G context. 
You know about the Blind DoS attack, where the adversary sends a RRCSetupRequest using a TMSI value of an existing connection and a new RNTI value. 
You are given a set of messages between a gNB and multiple UEs in chronological order.
Based on the understanding of the given attack, you will need to determine whether the following message sequence contains a Blind DoS attack or not.
Remember, you must either say 'Normal' without any explanation or 'Anomalous' with an explanation."""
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

def construct_prompt_zeroshot_unordered_with_prev_message_short_simplecot(sequence, prev_msg):
    messages = []
    messages.append(
        {
            "role": "system",
            "content": f"""You are an expert anomaly detecting assistant in the 5G context. 
You know about the Blind DoS attack, where the adversary sends a RRCSetupRequest using a TMSI value of an existing connection and a new RNTI value. 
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
    messages.append(
        {
            "role": "assistant",
            "content": "Let's think step by step"
        }
    )
    return messages

def construct_prompt_zeroshot_unordered_with_prev_message_short_customcot(sequence, prev_msg):
    messages = []
    messages.append(
        {
            "role": "system",
            "content": f"""You are an expert anomaly detecting assistant in the 5G context. 
You know about the Blind DoS attack, where the adversary sends a RRCSetupRequest using a TMSI value of an existing connection and a new RNTI value. 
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
    messages.append(
        {
            "role": "assistant",
            "content": f"""Let's think step by step\n
Step 1: Check explicitly if an RRCSetupRequest message exists (mandatory for Blind DoS attack detection).
Step 2: Note the TMSI value used in this RRCSetupRequest.
Step 3: Check if a previous RRCSetupRequest (or subsequent message) exists with the same TMSI but a different RNTI.
Step 4: Classify the sequence explicitly as Anomalous if Step 3 condition is met and explain the reason. Otherwise classify as Normal.
"""
        }
    )
    return messages

def construct_prompt_zeroshot_unordered_with_prev_message_nullcipher(sequence, prev_msg):
    messages = []
    messages.append(
        {
            "role": "system",
            "content": """You are an expert anomaly detecting assistant in the 5G context. 
You also know about the Null Cipher attack, where the adversary impersonates a UE during the security setup phase. Specifically, the attacker sends a SecurityModeFailure to the gNB in response to a legitimate RRC_SecurityModeCommand received by a UE. TMSI and RNTI values must be same of the legitimate RRC_SecurityModeCommand sent to the UE.
You are given a set of messages between a gNB and multiple UEs in chronological order.
Based on the understanding of the given attack, you will need to determine whether the following message sequence contains an attack or not.
Remember, you must either say 'Normal' without anything or 'Anomalous' with an explanation."""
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

def construct_prompt_zeroshot_unordered_with_prev_message_downlinkdos(sequence, prev_msg):
    messages = []
    messages.append(
        {
            "role": "system",
            "content": f"""You are an expert anomaly detecting assistant in the 5G context. 
You know about the Downlink DoS attack, where the adversary overshadows the response for the Authenticationrequest from a UE. Specifically, the attacker drops the UE's response for the Authenticationrequest message. As a result, Authenticationresponse or Authenticationreject message will be missing after the Authenticationrequest from the UE.
You are given a set of messages between a gNB and multiple UEs in chronological order.
Based on the understanding of the given attack, you will need to determine whether the following message sequence contains an attack or not. If you detect a Downlink DoS scenario (i.e., an Authentication Request is not followed by either Authentication Response or Authentication Reject), you must classify the very next message as "Anomalous", because the attack message itself does not explicitly appear in the logs.
Remember, you must either say 'Normal' without anything or 'Anomalous' with an explanation."""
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

def construct_prompt_zeroshot_unordered_with_prev_message_downlinkimsi(sequence, prev_msg):
    messages = []
    messages.append(
        {
            "role": "system",
            "content": """You are an expert anomaly detecting assistant in the 5G context. 
You know about the Downlink IMSI Extractor attack, where the gNB receives an Identityresponse without a preceding Identityrequest with corresponding TMSI and RNTI.
You are given a set of messages between a gNB and multiple UEs in chronological order.
Based on the understanding of the given attack, you will need to determine whether the following message sequence contains an attack or not.
Remember, you must either say 'Normal' without anything or 'Anomalous' with an explanation."""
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


def window_to_text_feedback(win, prev_msg):
    sequence = prev_msg + "\n" + win
    return sequence

def create_windows(sequences, size):
    processed_windows = []
    for i in range(len(sequences) - size + 1):
        current_window = sequences[i:i + size]
        processed_windows.append(current_window)
    return processed_windows


normal = "Normal"
anomalous = "Anomalous"
        
for win_size in range(1,2):
    results = {}
    max_length = 0
    window_size = win_size
    test_windows = create_windows(data, window_size)

    llm = LLM(model=model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    sampling_params = SamplingParams(temperature=0, top_p=1, max_tokens=1000)

    i=0
    accuracy = []
    episodes = []
    actual = []
    predict = []
    reasons = []
    times = []
    messages = []
    gen_text = []
    prev_message = None
    prev_messages = {}

    for window in test_windows:
        i += 1
        manual_mapping = ""
        start_time = time.time()
        window_dct = window.to_dict(orient="records")
        window_text = window_to_text(window_dct)

        tmsi_value = window.iloc[-1,1]
        if tmsi_value in prev_messages:
            prev_message = prev_messages[tmsi_value]
        else:
            prev_message = ""
        prev_messages[tmsi_value] = window_text.split("\n")[-1]
        
        # custom_prompt = construct_prompt_zeroshot_unordered_with_prev_message(window_text, prev_message) #unordered + zero-shot + prev message
        if attack_type == "blind" or attack_type == "hypo":
            # custom_prompt = construct_prompt_zeroshot_unordered_with_prev_message(window_text, prev_message) #unordered + zero-shot + prev message
            # custom_prompt = construct_prompt_zeroshot_unordered_with_prev_message_short(window_text, "") #unordered + zero-shot + short desc + old
            custom_prompt = construct_prompt_zeroshot_unordered_with_prev_message_short(window_text, prev_message) #unordered + zero-shot + prev message + short desc
            # custom_prompt = construct_prompt_zeroshot_unordered_with_prev_message_short_explain(window_text, prev_message) #unordered + zero-shot + prev message + short desc + explanation
            # custom_prompt = construct_prompt_zeroshot_unordered_with_prev_message_short_simplecot(window_text, prev_message) #unordered + zero-shot + prev message + short desc + simple CoT
            # custom_prompt = construct_prompt_zeroshot_unordered_with_prev_message_short_customcot(window_text, prev_message) #unordered + zero-shot + prev message + short desc + custom CoT
        elif attack_type == "null":
            custom_prompt = construct_prompt_zeroshot_unordered_with_prev_message_nullcipher(window_text, prev_message)
        elif attack_type == "ddos":
            custom_prompt = construct_prompt_zeroshot_unordered_with_prev_message_downlinkdos(window_text, prev_message)
        elif attack_type == "dimsi":
            custom_prompt = construct_prompt_zeroshot_unordered_with_prev_message_downlinkimsi(window_text, prev_message)
        else:
            print("Attack type undefined")
            exit()
        
        full_prompts = [tokenizer.apply_chat_template(custom_prompt, tokenize=False, add_generation_prompt=True)]

        target = 1 if any(window['Label']) else 0

        p = {"prompt":full_prompts, "Label": target}

        output = llm.generate(p['prompt'], sampling_params)[0]
        actual_prompt = output.prompt
        generated_text = output.outputs[0].text.strip()
        gen_text.append(generated_text)
        answer = generated_text
        
        if anomalous.lower() in answer.lower():
            answer = anomalous
            prediction = 1
        elif normal.lower() in answer.lower():
            answer = normal
            prediction = 0
        else:
            actual.append(target)
            predict.append(np.nan)
            times.append(time.time()-start_time)
            continue
        end_time = time.time()

        prev_message = window_text
        times.append(end_time-start_time)
        actual.append(target)
        predict.append(prediction)
        reasons.append(answer)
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
    
    print(f"{accuracy},{precision},{recall},{f1},{fpr}")

    del llm
    torch.cuda.empty_cache()
    pd.DataFrame(results).to_csv(f"{attack_type}-{win_size}.csv")

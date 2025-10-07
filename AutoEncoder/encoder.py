import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder

from encoding import  nas_emm_code_NR, rrc_dl_ccch_code_NR, rrc_dl_dcch_code_NR,rrc_ul_ccch_code_NR, rrc_ul_dcch_code_NR


class Encoder:
    def __init__(self):
        self.identifier_features = ['rnti', 'tmsi']
        self.categorical_features = ['msg']
        self.numerical_features = [] # ['cipher_alg', 'int_alg']
        
        # Categorical variables (msg) encoder
        msg_dicts = [nas_emm_code_NR, rrc_dl_ccch_code_NR, rrc_dl_dcch_code_NR, rrc_ul_ccch_code_NR, rrc_ul_dcch_code_NR]
        possible_categories = {
            'msg': [value for d in msg_dicts for value in d.values()]
        }
        self.msg_encoder = OneHotEncoder(categories=[possible_categories[feature] for feature in self.categorical_features], sparse_output=False)

        self.id_encoder = None

    def encode_mobiflow(self, df: pd.DataFrame, sequence_length: int) -> np.array:
        # Reshape data to include sequences of network traces
        num_sequences = df.shape[0] - sequence_length + 1
        X_sequences = []
        for i in range(num_sequences):
            if i+sequence_length > df.shape[0]:
                break
            seq = df[i:i + sequence_length]
            X_sequences.append(self.encode_sequence(seq, sequence_length))

        return np.array(X_sequences)

    def encode_mobiflow_with_tmsi_context(self, df: pd.DataFrame, sequence_length: int) -> np.array:
        X_sequences = []
        tmsi_last_msg_history = {}

        num_sequences = df.shape[0] - sequence_length + 1
        for i in range(num_sequences):
            # 1. Get the current window
            window_df = df.iloc[i : i + sequence_length]

            # 2. Identify the target TMSI from the *last* message in the window
            last_row_in_window = window_df.iloc[-1]
            target_tmsi = last_row_in_window['tmsi']

            # 3. Retrieve the context message from history
            # Use a default "NO_CONTEXT" value if the TMSI hasn't been seen before.
            context_msg_content = tmsi_last_msg_history.get(target_tmsi, "NO_CONTEXT")

            # 4. Create a DataFrame row for the context message
            # This row mimics the structure of other messages for consistent encoding.
            # It uses the identifiers of the last message in the window.
            context_row = last_row_in_window.copy()
            context_row['msg'] = context_msg_content
            context_df = pd.DataFrame([context_row])

            # 5. Combine the context row and the window into a single DataFrame
            combined_df = pd.concat([context_df, window_df], ignore_index=True)

            # 6. Encode the combined sequence (length is now sequence_length + 1)
            encoded_vector = self.encode_sequence(combined_df, sequence_length + 1)
            X_sequences.append(encoded_vector)

            # 7. IMPORTANT: Update the history using the messages from the current window.
            # This makes their history available for subsequent windows.
            for _, row in window_df.iterrows():
                tmsi_last_msg_history[row['tmsi']] = row['msg']

        return np.array(X_sequences)

    def encode_sequence(self, df: pd.DataFrame, sequence_len: int) -> np.array:
        encoded_features = []
        # in-sequence encode msg
        if "msg" in self.categorical_features:
            encoded_cat_features = self.msg_encoder.fit_transform(df[self.categorical_features])
            encoded_features.append(encoded_cat_features)

        # in-sequence encode device IDs
        if self.id_encoder is None:
            self.id_encoder = OneHotEncoder(categories=[list(range(0, sequence_len))], sparse_output=False) # max device ID depends on sequence len

        # rnti
        if "rnti" in self.identifier_features:
            unique_rnti = df['rnti'].unique()
            rnti_mapping = {rnti: idx for idx, rnti in enumerate(unique_rnti)}
            rnti_mapped = df['rnti'].map(rnti_mapping)
            encoded_rnti = self.id_encoder.fit_transform(rnti_mapped.values.reshape(-1, 1))
            encoded_features.append(encoded_rnti)

        # tmsi
        if "tmsi" in self.identifier_features:
            unique_tmsi = df['tmsi'].unique()
            # tmsi_mapping = {tmsi: idx+1 for idx, tmsi in enumerate(unique_tmsi)} # tmsi starting from 1
            # tmsi_mapping[0] = 0 # 0 tmsi is fixed
            tmsi_mapping = {tmsi: idx for idx, tmsi in enumerate(unique_tmsi)} # tmsi starting from 1
            tmsi_mapped = df['tmsi'].map(tmsi_mapping)
            encoded_tmsi = self.id_encoder.fit_transform(tmsi_mapped.values.reshape(-1, 1))
            encoded_features.append(encoded_tmsi)

        # imsi
        if "imsi" in self.identifier_features:
            unique_imsi = df['imsi'].unique()
            imsi_mapping = {imsi: idx for idx, imsi in enumerate(unique_imsi)}
            imsi_mapped = df['imsi'].map(imsi_mapping)
            encoded_imsi = self.id_encoder.fit_transform(imsi_mapped.values.reshape(-1, 1))
            encoded_features.append(encoded_imsi)

        X = np.hstack(encoded_features)

        return X.flatten()

import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from model import Autoencoder
from encoder import Encoder


def create_windows(sequences, size):
    processed_windows = []
    for i in range(len(sequences) - size + 1):
        current_window = sequences[i:i + size]
        processed_windows.append(current_window)
    return processed_windows

Train = True

delimeter = ";"

df_original = pd.read_csv('../data/blinddos_unorder.csv', header=0, names=["rnti", "tmsi", "msg", "label"], delimiter=delimeter)
results = {}
for sequence_length in range (1,11):
    model_path = f"models/autoencoder_unordered_new_model_win{sequence_length}.pth"
    encoder = Encoder()
    if Train:
        df = df_original[0:700]
        df = df[df["label"] == 0]

        X_sequences = encoder.encode_mobiflow_with_tmsi_context(df, sequence_length)
        print(X_sequences.shape)

        # Split data into training and test sets
        seed = 2 # 42
        indices = np.arange(X_sequences.shape[0])
        val_portion = 0.2 # size of validation set
        X_train, X_test, indices_train, indices_test = train_test_split(X_sequences, indices, test_size=val_portion, random_state=seed)

        # Convert to PyTorch tensors
        X_train = torch.tensor(X_train, dtype=torch.float32)
        X_test = torch.tensor(X_test, dtype=torch.float32)

        # Create DataLoader for training
        train_dataset = TensorDataset(X_train, X_train)
        train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

        # Define the Autoencoder model
        input_dim = X_train.shape[1]
        model = Autoencoder(input_dim)

        # Compile and train the model
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        num_epochs = 500
        i = 0
        with tqdm(total=num_epochs, desc=f'Total Epochs: {num_epochs}', unit='batch') as pbar:
            for epoch in range(num_epochs):
                for data in train_loader:
                    inputs, _ = data
                    outputs = model(inputs)
                    loss = criterion(outputs, inputs)

                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                # if (epoch+1) % 10 == 0:
                #     print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.6f}')
                pbar.set_postfix(loss=loss.item())
                pbar.update(1)

        with torch.no_grad():
            reconstructions = model(X_train)
            reconstruction_error = torch.mean((X_train - reconstructions) ** 2, dim=1)
            percentile = 99
            threshold = np.percentile(reconstruction_error.numpy(), percentile) # we assume the training set contains X% anomalous data
            # alternative: (1) use maximum reconstruction error (2) take average

        torch.save({'model': model, "threshold": threshold}, model_path)
        print(f"Model saved to {model_path}")


    df = df_original
    df = df.reset_index(drop=True)
    X_sequences = encoder.encode_mobiflow_with_tmsi_context(df, sequence_length)

    # Convert to PyTorch tensors
    X_test = torch.tensor(X_sequences, dtype=torch.float32)

    # Load the saved model
    input_dim = X_test.shape[1]  # This should match the input_dim used during training

    model = Autoencoder(input_dim)
    model = torch.load(model_path)['model']
    model.eval()
    print(f"Model loaded from {model_path}")

    # Detect anomalies
    with torch.no_grad():
        reconstructions = model(X_test)
        reconstruction_error = torch.mean((X_test - reconstructions) ** 2, dim=1)

    threshold = torch.load(model_path)['threshold']
    anomalies = reconstruction_error > threshold

    labels = df['label']
    label_windows = create_windows(labels, sequence_length)
    test_labels = [1 if (series == 1).any() else 0 for series in label_windows]

    predictions = [1 if a == True else 0 for a in anomalies]
    tn, fp, fn, tp = confusion_matrix(test_labels, predictions, labels=[0,1]).ravel()
    precision = tp / (tp + fp)
    accuracy = (tp + tn) / len(test_labels)
    recall = tp / (tp + fn)
    f1 = 2 * (precision * recall) / (precision + recall)
    fpr = fp / (fp + tn)
    fnr = fn/(tp+fn)
    results[str(sequence_length)] = [accuracy, precision, recall, f1, fpr, fnr]

for key in results.keys():
    print(f'{key},{str(results[key])[1:-1].replace(" ", "")}')
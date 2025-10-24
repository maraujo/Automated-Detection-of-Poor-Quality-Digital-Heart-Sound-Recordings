import torch
# Load_model named best_model_cross_validation.pt
import torch.nn as nn
import os
from torch.utils.data import DataLoader
import os
import torch
import torchaudio
import pandas as pd
from functools import lru_cache
from torch.utils.data import Dataset
import sklearn.model_selection as model_selection
import torch.nn.functional as F
import logging
from torchmetrics.classification import BinaryAUROC, BinaryF1Score, ConfusionMatrix, BinarySpecificityAtSensitivity


class CicorVsNoiseDataset(Dataset):
    def __init__(self, root='./dataset/cicorvsnoise/10s', train=True, transforms=None, is_cv=False, k_folds=10, fold_index=None):
        self.transforms = transforms
        self.local_path = root
        self.train = train
        
        if train:
            self.labels = "train.csv"
        else:
            self.labels = "test.csv"
       
        if os.path.exists(os.path.join(self.local_path, self.labels)):
            self.labels = pd.read_csv(
                os.path.join(self.local_path, self.labels))
        
        # If it is cross-validation, we load both train and test csv files, use sklearn to split the data, and select the fold_index
        if is_cv:
            df_1 = pd.read_csv(os.path.join(self.local_path, "train.csv"))
            df_2 = pd.read_csv(os.path.join(self.local_path, "test.csv"))
            all_data = pd.concat([df_1, df_2], ignore_index=True)
            folds = model_selection.KFold(n_splits=k_folds, shuffle=True, random_state=42)
            all_data_folds = [*enumerate(folds.split(all_data))]
            train_folds = [*enumerate(folds.split(df_1))]
            test_folds = [*enumerate(folds.split(df_2))]
            

            if self.train:
                train_fold = train_folds[fold_index]
                self.labels = df_1.iloc[train_fold[1][0]]
            else:
                test_fold = test_folds[fold_index]
                self.labels = df_2.iloc[test_fold[1][0]]    
        


    def load_audio(self, file_path):
        signal, sr = torchaudio.load(file_path)
        return signal

    def load_and_transform_audio(self, file_name: str):
        if os.path.exists(os.path.join(self.local_path, file_name)):
            audio_data = self.load_audio(
                os.path.join(self.local_path, file_name))

        if self.transforms:
            for transform in self.transforms:
                audio_data = transform(audio_data)

        return audio_data

    def __len__(self):
        return len(self.labels)

    @lru_cache(maxsize=50000)
    def __getitem__(self, index: int):
        record = self.labels.iloc[index]
        file_id = record["uuid"]
        label = record["label"]

        if (label == 0):
            audio_data = self.load_and_transform_audio(
                file_name=f"{file_id}_mix.wav")
        else:
            audio_data = self.load_and_transform_audio(
                file_name=f"{file_id}.wav")

        
        return audio_data, torch.tensor(label, dtype=torch.long)
 
class STFT(nn.Module):
    def __init__(self, hop_length=412, n_fft=1024):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length

    def __call__(self, pcg_signal):
        
        window = torch.hann_window(self.n_fft, device=pcg_signal.device, dtype=pcg_signal.dtype)

        stft_result = torch.stft(
            pcg_signal, 
            n_fft=self.n_fft,
            hop_length=self.hop_length, 
            win_length=self.n_fft, 
            window=window,
            return_complex=True
        )
        
        magnitude = torch.abs(stft_result)
        return torchaudio.transforms.AmplitudeToDB()(magnitude).squeeze().permute(1, 0)


class PaddingTransform(nn.Module):
    def __init__(self, target_rows=40000):
        super().__init__()
        self.target_rows = target_rows

    def __call__(self, pcg_signal):
        pcg_signal = pcg_signal.squeeze()
        padding_size = self.target_rows - pcg_signal.size(0)

        if padding_size > 0:
            return F.pad(pcg_signal, (0, padding_size), "constant", 0)

        return pcg_signal


class NormalizeTransform0e1(nn.Module):
    def __init__(self):
        super().__init__()

    def __call__(self, pcg_signal):

        min_val = pcg_signal.min()
        max_val = pcg_signal.max()
        normalized_mel_spectrogram = (
            pcg_signal - min_val) / (max_val - min_val)

        return normalized_mel_spectrogram


class NormalizeTransform1e1(nn.Module):
    def __init__(self):
        super().__init__()

    def __call__(self, pcg_signal):
        # Verifica se o tensor está vazio
        if pcg_signal.numel() == 0:
            return pcg_signal

        min_val = pcg_signal.min()
        max_val = pcg_signal.max()

        # Evita divisão por zero no caso de um sinal constante
        if max_val == min_val:
            return torch.zeros_like(pcg_signal)

        # Normaliza para [0, 1]
        normalized_signal = (pcg_signal - min_val) / (max_val - min_val)

        # Ajusta para [-1, 1]
        normalized_signal = 2 * normalized_signal - 1

        return normalized_signal           

transforms = [
    PaddingTransform(),
    STFT(),
    NormalizeTransform1e1(),
]



def apply_tests(model, test_loader, device):
    true_labels = []
    output_list = []

    model.eval()
    for images, label in test_loader:

        images = images.to(device)
        with torch.no_grad():
            output = model(images)
            label = label.unsqueeze(1).to(device=device, dtype=torch.float32)
            output_list.extend(output.tolist())
            true_labels.extend(label.tolist())

    return true_labels, output_list   



def print_metrics(true_labels, output_list):
    b_auroc = BinaryAUROC()
    auroc = b_auroc(torch.tensor(output_list),
                    torch.tensor(true_labels)).item() * 100
    print(f"AUROC: {auroc}")
    logging.info(f"AUROC: {auroc}")
    

    f1 = BinaryF1Score()
    f1_value = (f1(torch.tensor(output_list),
             torch.tensor(true_labels)) * 100).item()
    print(f"F1: {f1_value}")

    sensitivity = BinarySpecificityAtSensitivity(min_sensitivity=0.5)
    specificity, sensitivity = sensitivity(
        torch.tensor(output_list), torch.tensor(true_labels, dtype=torch.int32))

    print(f"Specificity: {specificity * 100}")
    print(f"Sensitivity: {sensitivity * 100}")
    logging.info(f"Specificity: {specificity * 100}")
    logging.info(f"Sensitivity: {sensitivity * 100}")

    confmat = ConfusionMatrix(task="binary", num_classes=2)
    value = confmat(torch.tensor(output_list), torch.tensor(true_labels))
    
    # Tensor to array conversion
    value = value.numpy()
    true_positive = value[1, 1]
    true_negative = value[0, 0]
    false_positive = value[0, 1]
    false_negative = value[1, 0]
    print(f"Confusion Matrix: {value}")
    logging.info(f"Confusion Matrix: {value}")
    result_metrics = {
        "auroc": auroc,
        "f1": f1_value,
        "specificity": specificity.item() * 100,
        "sensitivity": sensitivity.item() * 100,
        "true_positive": true_positive,
        "true_negative": true_negative,
        "false_positive": false_positive,
        "false_negative": false_negative
    }
    return result_metrics

if __name__ == "__main__":
    # Load the model - this should work now that we have the correct module path
    results_all_folds = []
    for fold_index in range(0,10):
        validation_dataset = CicorVsNoiseDataset(transforms=transforms, train=False, is_cv=True, fold_index=fold_index)
        test_loader = DataLoader(validation_dataset, batch_size=65, shuffle=True)

        print("Start Test Data Collection")

        count = 0
        for data, _ in validation_dataset:
            if count % 100 == 0:
                print(f"Loading Fold {fold_index} - Test Data Sample {count} / {len(validation_dataset)}")
                # break
            count += 1


    
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = torch.jit.load("model_fold_" + str(fold_index) + ".pt", map_location=device)
        model.eval()  # good practice, though TorchScript saves eval state
        model = model.to(device)
        # Evaluate the model
        true_labels, output_list = apply_tests(model, test_loader, device)
        results = print_metrics(true_labels, output_list)
        results["fold"] = fold_index
        results_all_folds.append(results)
    # Save all folds results to a csv file
    results_df = pd.DataFrame(results_all_folds)
    today = pd.Timestamp.now().strftime("%Y-%m-%d")
    results_df.to_csv(f"results_all_folds_{today}.csv", index=False)

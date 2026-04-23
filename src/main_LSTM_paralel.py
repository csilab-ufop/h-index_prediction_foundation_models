# implementação do modelo LSTM para previsão do h-index, com paralelização.

import os
import glob
import csv
import copy
import random
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from joblib import Parallel, delayed
from concurrent.futures import ProcessPoolExecutor

DATASET_PATH = './dataset/'
OUTPUT_DIR = './resultados/'
OUTPUT_CSV = os.path.join(OUTPUT_DIR, 'lstm_resultados.csv')

# Configurações de Reproducibilidade
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)
    torch.backends.cudnn.deterministic = True

# Dispositivo
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Parâmetros da Janela Deslizante
MIN_CONTEXT = 4
MAX_CONTEXT = 12
MAX_HORIZON = 10

# Grid Search Hiperparâmetros
HIDDEN_SIZES = [16]
NUM_LAYERS_LIST = [1, 2]
DROPOUT_RATES = [0]

# Configurações de Treino
BATCH_SIZE = 64
EPOCHS = 300
PATIENCE = 200  # Early Stopping

# Número de processos paralelos para geração de janelas e treinamento
WORKS = 3

print(f"=== INICIANDO SCRIPT LSTM ===")
print(f"Dispositivo: {DEVICE}")
print(f"Entrada: {DATASET_PATH}")
print(f"Saída: {OUTPUT_CSV}")

# Criar diretório de saída se não existir
os.makedirs(OUTPUT_DIR, exist_ok=True)

def process_single_file(file_path):
    # Processa um único arquivo CSV e retorna suas janelas.
    windows = []
    try:
        df = pd.read_csv(file_path).sort_values('year')
        author_id = str(df['author_id'].iloc[0]) if 'author_id' in df.columns else os.path.basename(file_path).replace('.csv', '')
        
        h_values = df['hindex_historico_correto'].values
        years = df['year'].values
        h_diff = np.diff(h_values, prepend=0)
        total_len = len(h_values)
        
        for context_size in range(MIN_CONTEXT, MAX_CONTEXT + 1):
            for i in range(context_size, total_len - 1):
                start_idx = i - context_size
                input_diff = h_diff[start_idx : i]
                available_horizon = min(MAX_HORIZON, total_len - i)
                if available_horizon < 1: continue
                
                windows.append({
                    'id': author_id,
                    'cutoff_year': years[i-1],
                    'context_len': context_size,
                    'input_diff': input_diff.astype(np.float32),
                    'ground_truth_diff': h_diff[i : i + available_horizon].astype(np.float32),
                    'ground_truth_h': h_values[i : i + available_horizon],
                    'last_h': h_values[i-1]
                })
    except:
        pass
    return windows

def generate_windows_parallel(file_list, desc="Processando"):
    all_windows = []
    with ProcessPoolExecutor(max_workers=WORKS) as executor:
        results = list(tqdm(executor.map(process_single_file, file_list), 
                            total=len(file_list), desc=desc))
    
    for res in results:
        all_windows.extend(res)
    return all_windows


class HIndexSeqDataset(Dataset):
    def __init__(self, data_records, scaler=None, is_train=True):
        self.data = data_records
        
        if is_train and scaler is None:
            all_deltas = []
            for rec in data_records:
                all_deltas.extend(rec['input_diff'])
                all_deltas.extend(rec['ground_truth_diff'])
            
            self.scaler = StandardScaler()
            # Reshape necessário para o scaler (-1, 1)
            self.scaler.fit(np.array(all_deltas).reshape(-1, 1))
        else:
            self.scaler = scaler

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        rec = self.data[idx]
        
        src = rec['input_diff'].reshape(-1, 1)
        trg = rec['ground_truth_diff'].reshape(-1, 1)
        
        # Normalização
        if self.scaler:
            src = self.scaler.transform(src)
            trg = self.scaler.transform(trg)
            
        return {
            'src': torch.tensor(src, dtype=torch.float32),
            'trg': torch.tensor(trg, dtype=torch.float32),
            'last_h': rec['last_h'],
            'id': rec['id'],
            'cutoff_year': rec['cutoff_year'],
            'context_len': rec['context_len']
        }

def collate_fn(batch):
    src_list = [item['src'] for item in batch]
    trg_list = [item['trg'] for item in batch]
    
    # Pad com 0.0
    src_padded = pad_sequence(src_list, batch_first=True, padding_value=0.0)
    trg_padded = pad_sequence(trg_list, batch_first=True, padding_value=0.0)
    
    return {
        'src': src_padded,
        'trg': trg_padded,
        'last_h': [item['last_h'] for item in batch],
        'id': [item['id'] for item in batch],
        'cutoff_year': [item['cutoff_year'] for item in batch],
        'context_len': [item['context_len'] for item in batch]
    }

# ARQUITETURA DO MODELO (SEQ2SEQ)
class Encoder(nn.Module):
    def __init__(self, input_dim, hid_dim, n_layers, dropout):
        super().__init__()
        drop_val = dropout if n_layers > 1 else 0.0
        self.lstm = nn.LSTM(input_dim, hid_dim, n_layers, dropout=drop_val, batch_first=True)
        
    def forward(self, src):
        outputs, (hidden, cell) = self.lstm(src)
        return hidden, cell

class Decoder(nn.Module):
    def __init__(self, output_dim, hid_dim, n_layers, dropout):
        super().__init__()
        drop_val = dropout if n_layers > 1 else 0.0
        self.lstm = nn.LSTM(output_dim, hid_dim, n_layers, dropout=drop_val, batch_first=True)
        self.fc_out = nn.Linear(hid_dim, output_dim)
        
    def forward(self, input, hidden, cell):
        input = input.unsqueeze(1) # [batch, 1, dim]
        output, (hidden, cell) = self.lstm(input, (hidden, cell))
        prediction = self.fc_out(output.squeeze(1))
        return prediction, hidden, cell

class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        
    def forward(self, src, trg, teacher_forcing_ratio=0.5):
        batch_size = src.shape[0]
        trg_len = trg.shape[1]
        trg_vocab_size = 1 
        
        outputs = torch.zeros(batch_size, trg_len, trg_vocab_size).to(self.device)
        
        hidden, cell = self.encoder(src)
        
        input = src[:, -1, :]
        
        for t in range(trg_len):
            output, hidden, cell = self.decoder(input, hidden, cell)
            outputs[:, t, :] = output
            
            teacher_force = random.random() < teacher_forcing_ratio
            input = trg[:, t, :] if teacher_force else output
            
        return outputs

class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_model_state = None

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_model_state = copy.deepcopy(model.state_dict())
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.best_model_state = copy.deepcopy(model.state_dict())
            self.counter = 0


# Função worker para treinamento paralelo 
def train_one_model(config, train_windows, val_windows, scaler, device_name):
    hid, layers, drop = config['hid'], config['layers'], config['drop']
    device = torch.device(device_name)

    print(f"Treinando modelo com Configuração: HIDDEN={hid}, LAYERS={layers}, DROPOUT={drop}...")
    
    # Criar Datasets e Loaders dentro do worker para evitar erros de serialização
    train_ds = HIndexSeqDataset(train_windows, scaler=scaler, is_train=False)
    val_ds = HIndexSeqDataset(val_windows, scaler=scaler, is_train=False)
    
    t_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    v_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    # Setup do Modelo
    enc = Encoder(1, hid, layers, drop)
    dec = Decoder(1, hid, layers, drop)
    model = Seq2Seq(enc, dec, device).to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.MSELoss()
    early_stopping = EarlyStopping(patience=PATIENCE)
    
    for epoch in range(EPOCHS):
        model.train()
        for batch in t_loader:
            src, trg = batch['src'].to(device), batch['trg'].to(device)
            optimizer.zero_grad()
            output = model(src, trg, teacher_forcing_ratio=0.5)
            loss = criterion(output, trg)
            loss.backward()
            optimizer.step()
        scheduler.step()
        
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch in v_loader:
                src, trg = batch['src'].to(device), batch['trg'].to(device)
                output = model(src, trg, teacher_forcing_ratio=0.0)
                val_loss += criterion(output, trg).item()
        
        val_loss /= len(v_loader)
        early_stopping(val_loss, model)
        if early_stopping.early_stop: break


    print(f"Treinamento do modelo com Configuração: HIDDEN={hid}, LAYERS={layers}, DROPOUT={drop}, VAL_MSE={early_stopping.best_loss:.5f} finalizado {epoch+1} epochs.")

    return {
        'mse': early_stopping.best_loss,
        'config': config,
        'state_dict': early_stopping.best_model_state
    }


def main():
    all_files = glob.glob(os.path.join(DATASET_PATH, "*.csv"))
    if not all_files:
        print("ERRO: Nenhum arquivo encontrado.")
        return
    print(f"Total de Autores encontrados: {len(all_files)}")

    #  Separar 20% dos AUTORES para o Teste Final (Hold-out)
    train_dev_files, test_holdout_files = train_test_split(all_files, test_size=0.2, random_state=SEED)

    # Dos 80% restantes (Dev), separar para Grid Search: 80% Treino, 20% Validação
    train_grid_files, val_grid_files = train_test_split(train_dev_files, test_size=0.2, random_state=SEED)

    print(f"--- Distribuição de Autores ---")
    print(f"Treino Grid: {len(train_grid_files)} autores")
    print(f"Validação Grid: {len(val_grid_files)} autores")
    print(f"Teste Final (Hold-out): {len(test_holdout_files)} autores")
    print(f"-------------------------------")

    # Gerar Janelas Deslizantes para cada grupo de autores SEPARADAMENTE
    train_windows = generate_windows_parallel(train_grid_files, desc="Janelas Treino")
    val_windows = generate_windows_parallel(val_grid_files, desc="Janelas Validação")
    test_windows = generate_windows_parallel(test_holdout_files, desc="Janelas Teste")

    # Se algum conjunto ficar vazio (autores com séries muito curtas)
    if not train_windows or not val_windows or not test_windows:
        print("ERRO CRÍTICO: Um dos conjuntos de dados ficou vazio após a filtragem de tamanho.")
        return

    temp_ds = HIndexSeqDataset(train_windows, is_train=True)
    global_scaler = temp_ds.scaler
  
    print(f"\n--- Total de Amostras (Janelas) ---")
    print(f"Treino: {len(train_windows)}")
    print(f"Validação: {len(val_windows)}")
    print(f"Teste: {len(test_windows)}")

    configs = []
    for hid in HIDDEN_SIZES:
        for layers in NUM_LAYERS_LIST:
            for drop in DROPOUT_RATES:
                if not (layers == 1 and drop > 0.0):
                    configs.append({'hid': hid, 'layers': layers, 'drop': drop})

    print(f"\n=== INICIANDO GRID SEARCH PARALELO ({WORKS} threads) ===")
    # Execução Paralela
    results = Parallel(n_jobs=WORKS)(
        delayed(train_one_model)(c, train_windows, val_windows, global_scaler, DEVICE.type) 
        for c in configs
    )


    best_res = min(results, key=lambda x: x['mse'])
    best_mse = best_res['mse']
    best_config = best_res['config']
    best_model_state_global = best_res['state_dict']

    print("\n=== GRID SEARCH FINALIZADO ===")
    print(f"\nMelhor Configuração: {best_config} com MSE: {best_mse:.5f}")
    

    print("\n=== EXECUTANDO TESTE FINAL E EXPORTANDO CSV ===")
    
    # Reconstruir o melhor modelo
    best_model = Seq2Seq(
        Encoder(1, best_config['hid'], best_config['layers'], best_config['drop']),
        Decoder(1, best_config['hid'], best_config['layers'], best_config['drop']),
        DEVICE
    ).to(DEVICE)
    best_model.load_state_dict(best_model_state_global)
    best_model.eval()
    
    test_ds = HIndexSeqDataset(test_windows, scaler=global_scaler, is_train=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    scaler = global_scaler 
    
    csv_header = [
        'author_id', 'cutoff_year', 'context_size', 'horizon_step', 
        'valor_predito_float', 'valor_predito_round', 'valor_real', 
        'erro_abs', 'erro_quadratico'
    ]
    
    with open(OUTPUT_CSV, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
        
        with torch.no_grad():
            for batch in tqdm(test_loader, desc="Salvando Previsões"):
                src = batch['src'].to(DEVICE)
                trg = batch['trg'].to(DEVICE)
                
                ids = batch['id']
                last_hs = batch['last_h']
                cutoff_years = batch['cutoff_year']
                context_lens = batch['context_len']
                
                # Inferência
                output = best_model(src, trg, teacher_forcing_ratio=0.0)
                
                pred_deltas_norm = output.cpu().numpy()
                true_deltas_norm = trg.cpu().numpy()
                
                batch_sz = src.shape[0]
                horizon_len = pred_deltas_norm.shape[1]
                
                for i in range(batch_sz):
                    pred_deltas = scaler.inverse_transform(pred_deltas_norm[i]).flatten()
                    true_deltas = scaler.inverse_transform(true_deltas_norm[i]).flatten()
                    
                    # Reconstrução
                    base_h = last_hs[i]
                    pred_h_values = base_h + np.cumsum(pred_deltas)
                    true_h_values = base_h + np.cumsum(true_deltas)
                    
                    curr_id = ids[i]
                    curr_cutoff = cutoff_years[i]
                    curr_context = context_lens[i]
                    
                    # Iterar sobre o horizonte
                    for step in range(horizon_len):                        
                        real_val = true_h_values[step]
                        pred_val = pred_h_values[step]
                        
                        pred_round = int(np.round(pred_val))
                        pred_round = max(0, pred_round)
                        
                        real_round = int(np.round(real_val))
                        
                        writer.writerow([
                            curr_id,
                            curr_cutoff,
                            curr_context,
                            step + 1,
                            f"{pred_val:.4f}",
                            pred_round,
                            real_round,
                            abs(pred_round - real_round),
                            (pred_round - real_round)**2
                        ])

    print(f"Resultados salvos com sucesso em: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
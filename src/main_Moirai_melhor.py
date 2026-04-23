# Implementação do modelo MoiraiMoE usando a melhor configuração encontrada

import os
import glob
import csv
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.model_selection import train_test_split
import gc

try:
    from uni2ts.model.moirai_moe import MoiraiMoEForecast, MoiraiMoEModule
    from gluonts.dataset.common import ListDataset
except ImportError:
    print("ERRO: Biblioteca 'uni2ts' não encontrada. Instale via pip install git+...")
    exit(1)


GRID_CONFIGS = {
    'PATCH_SIZES': [8],   
    'AGGREGATIONS': ['median'], 
    'NUM_SAMPLES': [20]    
    # na versão final, só utilizamos o delta original    
}

# Configurações Fixas
MODEL_ID = "Salesforce/moirai-moe-1.0-R-base"
DATASET_PATH = './dataset/'
OUTPUT_DIR = './resultados/'
OUTPUT_CSV = os.path.join(OUTPUT_DIR, 'moirai_results_melhor.csv')

# Janela Deslizante
MIN_CONTEXT = 4
MAX_CONTEXT = 12
MAX_HORIZON = 10
SEED = 42
BATCH_SIZE = 64

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Executando em: {DEVICE}")


def generate_windows_from_files(file_list):
    sliding_windows = []
    
    for file_path in tqdm(file_list, desc="Lendo arquivos", leave=False):
        try:
            df = pd.read_csv(file_path).sort_values('year')
            
            if 'author_id' in df.columns:
                author_id = str(df['author_id'].iloc[0])
            else:
                author_id = os.path.basename(file_path).replace('.csv', '')

            h_values = df['hindex_historico_correto'].values
            
            # Transformação Delta
            h_diff = np.diff(h_values, prepend=0)
            total_len = len(h_values)

            
            for context_size in range(MIN_CONTEXT, MAX_CONTEXT + 1):
                for i in range(context_size, total_len - 1):
                    # Datas fictícias para GluonTS (necessário, mas irrelevante para o resultado)
                    start_date = pd.Timestamp("2000-01-01") + pd.to_timedelta(i - context_size, unit="D")
                    
                    available_horizon = min(MAX_HORIZON, total_len - i)
                    if available_horizon < 1: continue
                    
                    input_diff = h_diff[i - context_size : i]
                    ground_truth_diff = h_diff[i : i + available_horizon]
                    ground_truth_h = h_values[i : i + available_horizon]
                    
                    sliding_windows.append({
                        'id': author_id,
                        'cutoff_year': df['year'].iloc[i-1],
                        'context_len': context_size,
                        'start_date': start_date,
                        'input_diff': input_diff.astype(np.float32),
                        'ground_truth_diff': ground_truth_diff.astype(np.float32),
                        'ground_truth_h': ground_truth_h,
                        'last_h': h_values[i-1],
                        'horizon_len': available_horizon
                    })
        except Exception:
            continue
            
    return sliding_windows

def prepare_gluon_dataset(windows_list):
    gluon_data = []
    for rec in windows_list:
        gluon_data.append({
            "start": rec['start_date'],
            "target": rec['input_diff']
        })
    return ListDataset(gluon_data, freq="D")

def evaluate_configuration(config, val_windows, module_ref):
    patch_size = config['patch_size']
    aggregation = config['aggregation']
    
    forecast_model = MoiraiMoEForecast(
        module=module_ref,
        prediction_length=MAX_HORIZON,
        context_length=MAX_CONTEXT,
        patch_size=patch_size,
        num_samples=config['num_samples'],
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
    )
    
    predictor = forecast_model.create_predictor(batch_size=BATCH_SIZE, device=DEVICE)
    val_dataset = prepare_gluon_dataset(val_windows)
    
    forecast_it = predictor.predict(val_dataset)
    
    total_mse = 0
    count = 0
    
    for rec, forecast in zip(val_windows, forecast_it):
        if aggregation == 'mean':
            pred_diff_full = forecast.mean
        elif aggregation == 'median':
            pred_diff_full = forecast.quantile(0.5)
            
        horizon_needed = rec['horizon_len']
        pred_diff = pred_diff_full[:horizon_needed]

        pred_diff = np.maximum(pred_diff, 0)

        base_h = rec['last_h']
        pred_h = base_h + np.cumsum(pred_diff)
        real_h = rec['ground_truth_h']
        
        mse_series = np.mean((pred_h - real_h)**2)
        total_mse += mse_series
        count += 1
        
    return total_mse / count if count > 0 else float('inf')

def main():
    all_files = glob.glob(os.path.join(DATASET_PATH, "*.csv"))
    if not all_files:
        print("Nenhum arquivo encontrado.")
        return
    
    print(f"Total Autores: {len(all_files)}")

    print("Gerando janelas de teste final...")
    test_windows = generate_windows_from_files(all_files)
    
    print(f"Carregando pesos do modelo {MODEL_ID} na VRAM...")
    module = MoiraiMoEModule.from_pretrained(MODEL_ID)
    
    best_config = {
        'patch_size': GRID_CONFIGS['PATCH_SIZES'][0],
        'aggregation': GRID_CONFIGS['AGGREGATIONS'][0],
        'num_samples': GRID_CONFIGS['NUM_SAMPLES'][0]
    }
    
    print(f"Melhor configuração selecionada: {best_config}, max_context={MAX_CONTEXT}")

    print(f"\nGerando CSV final...")

    final_model = MoiraiMoEForecast(
        module=module,
        prediction_length=MAX_HORIZON,
        context_length=MAX_CONTEXT,
        patch_size=best_config['patch_size'],
        num_samples=best_config['num_samples'],
        target_dim=1,
        feat_dynamic_real_dim=0,
        past_feat_dynamic_real_dim=0,
    )
    predictor = final_model.create_predictor(batch_size=BATCH_SIZE, device=DEVICE)
    test_dataset = prepare_gluon_dataset(test_windows)
    forecast_it = predictor.predict(test_dataset)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_header = ['author_id', 'cutoff_year', 'context_size', 'horizon_step', 
                  'valor_predito_float', 'valor_predito_round', 'valor_real', 
                  'erro_abs', 'erro_quadratico']
    
    with open(OUTPUT_CSV, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)
        
        for rec, forecast in tqdm(zip(test_windows, forecast_it), total=len(test_windows)):
            if best_config['aggregation'] == 'mean':
                pred_diff_full = forecast.mean
            else:
                pred_diff_full = forecast.quantile(0.5)
            
            horizon_needed = rec['horizon_len']
            pred_diff = pred_diff_full[:horizon_needed]
            pred_diff = np.maximum(pred_diff, 0) 
            
            base_h = rec['last_h']
            pred_h_values = base_h + np.cumsum(pred_diff)
            real_h_values = rec['ground_truth_h']
            
            for step in range(len(real_h_values)):
                pred_val = pred_h_values[step]
                real_val = real_h_values[step]
                pred_r = int(np.round(pred_val))
                real_r = int(np.round(real_val))
                
                writer.writerow([
                    rec['id'], rec['cutoff_year'], rec['context_len'], step+1,
                    f"{pred_val:.4f}", pred_r, real_r,
                    abs(pred_r - real_r), (pred_r - real_r)**2
                ])

    print(f"Resultados salvos em: {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
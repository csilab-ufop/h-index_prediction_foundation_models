# implementação do modelo TimeFM para previsão do índice h de pesquisadores, Básica

import os
import glob
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import timesfm
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import csv


RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MIN_CONTEXT = 4
MAX_CONTEXT = 12
MAX_HORIZON = 10

print(f"Ambiente configurado. Dispositivo: {DEVICE}")

class HIndexDataset:
    def __init__(self, folder_path):
        self.folder_path = folder_path
        self.data_files = glob.glob(os.path.join(folder_path, "*.csv"))
        print(f"Inicialização: Encontrados {len(self.data_files)} arquivos de pesquisadores.")

    def load_and_process(self):
        sliding_windows = []
        
        print("Processando séries temporais e gerando janelas...")
        for file_path in tqdm(self.data_files):
            try:
                df = pd.read_csv(file_path).sort_values('year')

                if 'author_id' in df.columns:
                    author_id = str(df['author_id'].iloc[0])
                else:
                    author_id = os.path.basename(file_path).replace('.csv', '')

                # Garantia de Integridade: Dados até 2024
                df_full = df[df['year'] <= 2024].copy()
                
                if df_full.empty: continue

                h_values = df_full['hindex_historico_correto'].values
                years = df_full['year'].values

                # Transformação Delta (h(t) - h(t-1))
                h_diff = np.diff(h_values, prepend=0)
                total_len = len(h_values)

                # Lógica da Janela Deslizante
                for context_size in range(MIN_CONTEXT, MAX_CONTEXT + 1):
                    for i in range(context_size, total_len - 1):
                        
                        # Contexto (Input)
                        start_idx = i - context_size
                        input_diff = h_diff[start_idx : i]
                        
                        last_h_value = h_values[i-1]
                        cutoff_year = years[i-1]

                        # Horizonte Real (Target)
                        available_horizon = min(MAX_HORIZON, total_len - i)
                        if available_horizon < 1: continue

                        ground_truth_diff = h_diff[i : i + available_horizon]
                        ground_truth_h = h_values[i : i + available_horizon]

                        sliding_windows.append({
                            'id': author_id,
                            'context_len': context_size,
                            'cutoff_year': cutoff_year,
                            'input_diff': input_diff.astype(np.float32),
                            'ground_truth_diff': ground_truth_diff,
                            'ground_truth_h': ground_truth_h,
                            'last_h': last_h_value,
                            'horizon_len_available': available_horizon
                        })

            except Exception as e:
                print(f"Erro ao processar {file_path}: {e}")
                continue

        return sliding_windows

def run_inference_and_save(windows_data, tfm_model, output_file, batch_size=32):
    csv_header = [
        'author_id', 'cutoff_year', 'context_size', 'horizon_step',
        'valor_predito_float', 'valor_predito_round', 'valor_real',
        'erro_abs', 'erro_quadratico'
    ]
    
    # Garantir diretório de saída
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    print(f"Iniciando inferência para {len(windows_data)} janelas...")

    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(csv_header)

        for i in tqdm(range(0, len(windows_data), batch_size)):
            batch = windows_data[i:i+batch_size]
            batch_inputs = [rec['input_diff'] for rec in batch]

            point_forecast, _ = tfm_model.forecast(inputs=batch_inputs, horizon=MAX_HORIZON)

            # Processamento
            for j, forecast_diff in enumerate(point_forecast):
                rec = batch[j]

                # Reconstrução
                cumulative_growth = np.cumsum(forecast_diff)
                predicted_h_values = rec['last_h'] + cumulative_growth

                max_h = rec['horizon_len_available']
                
                for step in range(max_h):
                    real_val = rec['ground_truth_h'][step]
                    pred_val_float = predicted_h_values[step]
                    
                    # Arredondamento e Clamp (não negativo)
                    pred_val_round = max(0, int(np.round(pred_val_float)))

                    writer.writerow([
                        rec['id'],
                        rec['cutoff_year'],
                        rec['context_len'],
                        step + 1,
                        f"{pred_val_float:.4f}",
                        pred_val_round,
                        real_val,
                        abs(pred_val_round - real_val),
                        (pred_val_round - real_val)**2
                    ])

    return

def analyze_results(csv_file):
    print("\nCalculando métricas finais...")
    try:
        df = pd.read_csv(csv_file)
        
        # MAPE Seguro
        df['mape_row'] = np.where(
            df['valor_real'] == 0, 0,
            np.abs((df['valor_real'] - df['valor_predito_round']) / df['valor_real'])
        ) * 100

        mse = df['erro_quadratico'].mean()
        rmse = np.sqrt(mse)
        mae = df['erro_abs'].mean()
        mape = df['mape_row'].mean()

        print("-" * 30)
        print(f"MSE Global: {mse:.4f}")
        print(f"RMSE Global: {rmse:.4f}")
        print(f"MAE Global: {mae:.4f}")
        print(f"MAPE Global: {mape:.2f}%")
        print("-" * 30)
        
        # Salvar métricas por horizonte em arquivo texto
        metrics_by_horizon = df.groupby('horizon_step').agg({
            'erro_quadratico': lambda x: np.sqrt(np.mean(x)), # RMSE
            'erro_abs': 'mean'
        }).rename(columns={'erro_quadratico': 'RMSE', 'erro_abs': 'MAE'})
        
        print("\nMétricas por Horizonte:")
        print(metrics_by_horizon)
        
    except Exception as e:
        print(f"Erro na análise: {e}")


if __name__ == "__main__":
    DATASET_PATH = './dataset/' 
    OUTPUT_CSV = './resultados/timesfm_resultados.csv'

    # Carregar Dados
    dataset_loader = HIndexDataset(DATASET_PATH)
    windows_data = dataset_loader.load_and_process()
    
    if not windows_data:
        print("Nenhum dado gerado. Verifique o caminho da pasta.")
        exit()

    # Carregar Modelo
    print("Carregando TimesFM 2.5...")
    tfm = timesfm.TimesFM_2p5_200M_torch.from_pretrained(
        "google/timesfm-2.5-200m-pytorch",
        torch_compile=False
    )
    
    tfm.compile(timesfm.ForecastConfig(
        max_context=MAX_CONTEXT,
        max_horizon=MAX_HORIZON,
        normalize_inputs=True,
        infer_is_positive=True,
    ))

    sample_forecasts = run_inference_and_save(windows_data, tfm, OUTPUT_CSV)

    analyze_results(OUTPUT_CSV)

    print("\nProcesso concluído com sucesso!")
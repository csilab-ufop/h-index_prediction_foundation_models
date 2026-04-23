import pandas as pd
import requests
import time
import os
import concurrent.futures

def write_log(message, log_file="log.txt"):
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(message + "\n")


def get_author_info(author_id, log_prefix=""):
    url = f"https://api.openalex.org/authors/{author_id}"
    retries = 3
    base_wait = 5 # segundos
    
    for i in range(retries):
        try:
            response = requests.get(url)
            response.raise_for_status()
            time.sleep(0.1)
            return response.json()
        except requests.exceptions.RequestException as e:
            wait_time = base_wait * (i + 1)
            if e.response is not None and e.response.status_code == 429:
                retry_after = e.response.headers.get("Retry-After")
                if retry_after:
                    wait_time = int(retry_after) + 1
                print(f"{log_prefix} 429 Rate Limit (info). Esperando {wait_time}s...")
            else:
                print(f"{log_prefix} Erro ao buscar autor {author_id}: {e}. Esperando {wait_time}s. Tentativa {i+1}/{retries}")
                if retries - 1 == i:
                    write_log(f"{log_prefix} : {author_id} : {e}\n")

            
            time.sleep(wait_time)
            
    print(f"{log_prefix} FALHA MÁXIMA: Não foi possível buscar autor {author_id}.")
    return None


def find_first_publication_year_by_orcid(orcid, author_id, log_prefix=""):
    print(f"{log_prefix} Buscando primeiro ano consistente (gap < 5 anos)...")
    endpoint = 'https://api.openalex.org/works'
    
    filters_id = f'author.id:{author_id},is_paratext:false'
    
    group_by = 'publication_year'
    sort = 'key:asc' 
    
    url_id = f'{endpoint}?filter={filters_id}&group_by={group_by}&sort={sort}&per_page=10'
    
    url = url_id
    retries = 3
    base_wait = 5
    
    for i in range(retries):
        try:
            response = requests.get(url)
            response.raise_for_status()
            data = response.json()
            time.sleep(0.1) 
            
            group_results = data.get('group_by', [])
            
            years = []
            for entry in group_results:
                y_str = entry.get('key')
                if y_str and y_str.isdigit() and len(y_str) == 4:
                    years.append(int(y_str))
            
            if not years:
                print(f"{log_prefix} Nenhum ano de publicação encontrado.")
                return None

            # Verificação de Gap
            if len(years) == 1:
                print(f"{log_prefix} Apenas um ano encontrado: {years[0]}")
                return years[0]

            for k in range(len(years) - 1):
                current_year = years[k]
                next_year = years[k+1]
                diff = next_year - current_year
                
                # Se a diferença for menor que 5, é o início de uma sequência real
                if diff <= 5:
                    print(f"{log_prefix} Início consistente encontrado: {current_year} (Próximo: {next_year}, Gap: {diff})")
                    return current_year
                else:
                    # print(f"{log_prefix} Descartando outlier: {current_year} (Gap para {next_year} é {diff} anos)")
                    pass
            
            # Se o loop terminar e não achar nenhum par com gap < 5
            # pega o ÚLTIMO
            print(f"{log_prefix} Nenhuma sequência próxima encontrada. Usando o último da amostra: {years[-1]}")
            return years[-1]

        except requests.exceptions.RequestException as e:
            wait_time = base_wait * (i + 1)
            if e.response is not None and e.response.status_code == 429:
                retry_after = e.response.headers.get("Retry-After")
                if retry_after: wait_time = int(retry_after) + 1
                print(f"{log_prefix} 429 Rate Limit. Esperando {wait_time}s...")
            else:
                print(f"{log_prefix} Erro API: {e}. Esperando {wait_time}s.")
            
            time.sleep(wait_time)
            
    print(f"{log_prefix} FALHA MÁXIMA: Não foi possível determinar o ano para {author_id}.")
    return None

def get_all_author_works(orcid, author_id, first_pub_year, last_pub_year, log_prefix=""):
    # Busca todos os IDs de trabalhos e anos de publicação
    endpoint = 'https://api.openalex.org/works'
    # filters_orcid = (f'author.orcid:{orcid}', 'is_paratext:false', f'publication_year:{first_pub_year}-{last_pub_year}')
    filters_id = (f'author.id:{author_id}', 'is_paratext:false', f'publication_year:{first_pub_year}-{last_pub_year}')
    select_fields = 'id,publication_year'
    # url_orcid = f'{endpoint}?filter={",".join(filters_orcid)}&select={select_fields}'
    url_id = f'{endpoint}?filter={",".join(filters_id)}&select={select_fields}'
    # url = url_orcid if orcid else url_id
    url = url_id
    url_with_cursor = url + '&cursor={}'
    cursor = '*'
    all_works = []
    
    print(f"{log_prefix} Etapa 1: Coletando IDs de trabalhos ({first_pub_year}-{last_pub_year})...")
    
    while cursor:
        try:
            api_url = url_with_cursor.format(cursor)
            response = requests.get(api_url)
            response.raise_for_status()
            
            page_with_results = response.json()
            results = page_with_results.get('results', [])
            if not results: 
                break 
                
            all_works.extend(results)
            cursor = page_with_results.get('meta', {}).get('next_cursor')
            if cursor: 
                time.sleep(0.1)
                
        except requests.exceptions.RequestException as e:
            wait_time = 10
            if e.response is not None and e.response.status_code == 429:
                retry_after = e.response.headers.get("Retry-After")
                if retry_after: wait_time = int(retry_after) + 1
                print(f"{log_prefix} 429 Rate Limit (trabalhos). Esperando {wait_time}s e tentando mesmo cursor...")
            else:
                print(f"{log_prefix} Erro na paginação de trabalhos: {e}. Esperando {wait_time}s...")
            
            time.sleep(wait_time)
            continue 
        except Exception as e:
            print(f"{log_prefix} Erro inesperado (trabalhos): {e}"); break
            
    print(f"{log_prefix} Etapa 1: Concluída. {len(all_works)} trabalhos encontrados.")
    return all_works

def get_citation_history_for_work(work_id, log_prefix=""):
    endpoint = 'https://api.openalex.org/works'
    filters = f'cites:{work_id}'
    group_by = 'publication_year'
    url = f'{endpoint}?filter={filters}&group_by={group_by}&per_page=200'
    citation_history = {}
    
    retries = 3
    base_wait = 5

    for i in range(retries):
        try:
            response = requests.get(url)
            response.raise_for_status()
            data = response.json()
            
            for entry in data.get('group_by', []):
                year = entry.get('key')
                count = entry.get('count')
                if year and isinstance(year, str) and year.isdigit():
                    citation_history[int(year)] = count
                    
            time.sleep(0.1)
            return citation_history 
            
        except requests.exceptions.RequestException as e:
            if e.response is not None and e.response.status_code == 404:
                return {} # Não é um erro, só não tem citações. Sai do loop.

            wait_time = base_wait * (i + 1)
            if e.response is not None and e.response.status_code == 429:
                retry_after = e.response.headers.get("Retry-After")
                if retry_after: wait_time = int(retry_after) + 1
                print(f"{log_prefix} 429 Rate Limit (citações de {work_id}). Esperando {wait_time}s. Tentativa {i+1}/{retries}")
            else:
                 print(f"{log_prefix} Erro ao buscar citações para {work_id}: {e}. Esperando {wait_time}s. Tentativa {i+1}/{retries}")
            
            time.sleep(wait_time)
            
        except Exception as e:
             print(f"{log_prefix} Erro inesperado {work_id}: {e}. Tentando de novo em {wait_time}s...")
             time.sleep(wait_time)
             
    
    print(f"{log_prefix} FALHA MÁXIMA: Não foi possível buscar citações para {work_id} após {retries} tentativas.")
    return {} 


def calculate_hirsch_index(sorted_citations):
    sorted_citations.sort(reverse=True)
    def hirsch_rec(low, high):
        if low >= high: return low + 1
        mid = -(-(high + low) // 2)
        if sorted_citations[mid] >= mid + 1:
            return hirsch_rec(mid, high)
        else:
            return hirsch_rec(low, mid - 1)
    if not sorted_citations or sorted_citations[0] == 0: return 0
    else: return hirsch_rec(0, len(sorted_citations) - 1)

def build_master_citation_database(author_works_list, log_prefix=""):
    # Cria a "base de dados" em memória para um autor
    print(f"{log_prefix} Etapa 2: Construindo banco de dados de citações...")
    master_db = {}
    total_works = len(author_works_list)
    
    for i, work in enumerate(author_works_list):
        work_id = work.get('id')
        pub_year = work.get('publication_year')
        if not work_id or not pub_year: continue
            
        if (i + 1) % 50 == 0 or i == total_works - 1:
            print(f"{log_prefix}  Buscando {i+1}/{total_works}: {work_id}...")
            
        citation_history = get_citation_history_for_work(work_id, log_prefix)
        
        master_db[work_id] = {
            'publication_year': pub_year,
            'citation_history': citation_history
        }
    print(f"{log_prefix} Etapa 2: Concluída.")
    return master_db

def calculate_historical_h_index_series(master_db, target_years_range, log_prefix=""):
    # Calcula o h-index para cada ano localmente.
    print(f"{log_prefix} Etapa 3: Calculando série temporal de h-index ({target_years_range[0]}-{target_years_range[-1]})...")
    h_index_series = {}
    for h_year in target_years_range:
        historical_citation_counts = []
        publications_count_this_year = 0
        for work_id, data in master_db.items():
            if data['publication_year'] <= h_year:
                publications_count_this_year += 1
                citations_for_this_work_until_h_year = 0
                for cit_year, count in data['citation_history'].items():
                    if cit_year <= h_year:
                        citations_for_this_work_until_h_year += count
                historical_citation_counts.append(citations_for_this_work_until_h_year)
        
        h_index_for_year = calculate_hirsch_index(historical_citation_counts)
        h_index_series[h_year] = h_index_for_year 
    print(f"{log_prefix} Etapa 3: Concluída.")
    return h_index_series


def process_author(index, row, total_autores, output_dir, last_year):
    author_name = row['author_name']
    author_id = row['author_id']

    file_index = index + 1
    
    # Define um prefixo de log para sabermos qual thread é
    log_prefix = f"[{author_name} ({file_index}/{total_autores})]"
    print(f"{log_prefix} Iniciando processamento...")

    clean_author_name = "".join(author_name.split())
    
    filename = f"{file_index}{clean_author_name}.csv"
    output_path = os.path.join(output_dir, filename)

    # VERIFICA SE JÁ FOI FEITO
    if os.path.exists(output_path):
        # print(f"{log_prefix} Arquivo '{output_path}' já existe. Pulando.")
        # return f"Pulado: {author_name} (Arquivo {filename})"
        return f""

    try:
        # Pega o ORCID
        author_info = get_author_info(author_id, log_prefix)
        if not author_info:
            print(f"{log_prefix} Não foi possível buscar informações. Pulando..."); return f"Erro: {author_name}"
        
        orcid = author_info.get('orcid')
            
        # Pega o primeiro ano de publicação
        first_pub_year = find_first_publication_year_by_orcid(orcid, author_id, log_prefix )
        if not first_pub_year:
            print(f"{log_prefix} Não foi possível determinar o primeiro ano. Pulando..."); return f"Erro: {author_name}"
        
        if first_pub_year > last_year:
             print(f"{log_prefix} Autor publicou apenas após {last_year}. Pulando..."); return f"Erro: {author_name}"
            
        # Pega todos os trabalhos
        all_works_list = get_all_author_works(orcid, author_id, first_pub_year, last_year, log_prefix)
        if not all_works_list:
            print(f"{log_prefix} Nenhum trabalho encontrado. Pulando..."); return f"Erro: {author_name}"
            
        # Constrói o banco de dados de citações
        master_citation_db = build_master_citation_database(all_works_list, log_prefix)
            
        # Range de anos
        author_target_years = range(first_pub_year, last_year + 1)
        
        h_index_series = calculate_historical_h_index_series(master_citation_db, author_target_years, log_prefix)
        
        author_resultados = []
        for year, hindex in h_index_series.items():
            author_resultados.append({
                'author_id': author_id,
                'year': year,
                'hindex_historico_correto': hindex
            })

        if not author_resultados:
            print(f"{log_prefix} Nenhum dado de h-index gerado. Pulando salvamento.")
            return f"Sucesso (sem dados): {author_name}"

        df_author = pd.DataFrame(author_resultados)
        df_author.to_csv(output_path, index=False, header=True)
        
        print(f"SUCESSO: {log_prefix} Arquivo salvo em '{output_path}'")
        return f"Sucesso: {author_name}"

    except Exception as e:
        print(f"ERRO FATAL: {log_prefix} Falha inesperada: {e}")
        if os.path.exists(output_path):
            os.remove(output_path)
            print(f"{log_prefix} Arquivo parcial removido.")
        return f"Erro Fatal: {author_name} - {e}"


def main():
    # init_t = time.time()
    # input_file = "src/authorE.ods"  #TESTES
    input_file = "data/author.ods"
    LAST_YEAR_OF_ANALYSIS = 2024
    
    # Seguro 2
    MAX_WORKERS = 3 # quantidade de threads paralelas
    
    # Diretório de saída
    OUTPUT_DIR = "dataset" 
    # OUTPUT_DIR = "teste_data"  #TESTES

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Salvando arquivos individuais em: '{OUTPUT_DIR}/'")
    
    try:
        df = pd.read_excel(input_file, engine="odf")
    except Exception as e:
        print(f"Erro ao ler o arquivo {input_file}. Erro: {e}"); exit()

    if 'author_name' not in df.columns or 'author_id' not in df.columns:
        print("Colunas 'author_name' e 'author_id' não encontradas."); return

    total_autores = len(df)
    print(f"Iniciando processamento de {total_autores} autores com {MAX_WORKERS} threads paralelas...")

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS)
    
    futures = {}

    try:
        for index, row in df.iterrows():
            future = executor.submit(
                process_author, 
                index=index, 
                row=row, 
                total_autores=total_autores, 
                output_dir=OUTPUT_DIR, 
                last_year=LAST_YEAR_OF_ANALYSIS
            )
            futures[future] = row['author_name']

        # Agurada a conclusão das tarefas (onde Ctrl+C será pego)
        for future in concurrent.futures.as_completed(futures):
            author_name = futures[future]
            try:
                result = future.result()
                print(f"Thread finalizada para {author_name}. Status: {result}")
            except Exception as e:
                print(f"ERRO CRÍTICO na thread do autor {author_name}: {e}")

    except KeyboardInterrupt:
        print(f"\n\n!!! Interrupção por Ctrl+C detectada !!!")
        print("Cancelando tarefas pendentes e iniciando desligamento forçado...")

        executor.shutdown(wait=False, cancel_futures=True)
        print("Desligamento solicitado. O script terminará em breve.")
        
    except Exception as e:
        print(f"Erro geral inesperado na 'main': {e}")
        executor.shutdown(wait=False, cancel_futures=True)

    else:
        # total_time = time.time() - init_t
        print("\n--- Processamento normal finalizado. Fechando executor... ---")
        # print(f"Tempo total de execução: {total_time:.2f} segundos")
        executor.shutdown(wait=True)
        print(f"Verifique a pasta '{OUTPUT_DIR}' pelos arquivos CSV individuais.")

if __name__ == "__main__":
    main()
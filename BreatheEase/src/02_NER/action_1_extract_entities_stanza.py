#########################################################################################
#                                                                                       #
#   BreatheEase Scholar                                                                 #
#   Dissertação de Mestrado em Engenharia Informática e de Computadores (MEIC)          #
#   ISEL - Instituto Superior de Engenharia de Lisboa                                   #
#                                                                                       #
#   @author:       Fábio Rainho                                                         #
#   @email:                                                                             #
#   @date:         23 MAR 2025                                                          #
#   @version:      1.0                                                                  #
#                                                                                       #
#   @supervisors:  Matilde Pós-de-Mina Pato, Nuno Miguel Soares Datia                   #
#   @license:      MIT (ver LICENSE.txt)                                                #
#                                                                                       #
#########################################################################################

# ************************************************************************************* #
# ***********************************   IMPORT      *********************************** #
# ************************************************************************************* #
# ------------------------------------   PACOTES   ------------------------------------ #
#   Módulos padrão do sistema e manipulação do ambiente
import os                           #   Fornece funcionalidades para interagir com o sistema de arquivos e variáveis de ambiente

#   Manipulação de tempo e datas
import time                     #   Fornece funções relacionadas com tempo, medição de desempenho e pausas
from datetime import datetime   #   Fornece classes para manipulação avançada de datas e horas

#   Serialização e formatos de dados estruturados
import json #   Permite codificar e decodificar dados no formato JSON (JavaScript Object Notation)
import csv  #   Permite ler e escrever ficheiros no formato CSV (valores separados por vírgulas)

#   Tipagem estática e padrões avançados
from typing import (    #   Tipos para anotações estáticas e documentação:
    Dict, List, Tuple,  #   - Estruturas de dados tipadas
    Union               #   - União de tipos
)

#   Processamento de texto e linguagem
import stanza   #   Biblioteca completa para NLP com pipeli

#   Visualização e interface
from tqdm import tqdm   #   Fornece barras de progresso rápidas e personalizáveis para loops

# ------------------------------------  IMPRESSÃO   ----------------------------------- #
from utils.u0_system.utils_0_1_prints import log_and_print, log_close

# ----------------------------------  CONFIGURAÇÕES   --------------------------------- #
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# ------------------------------------  DIRETORIAS  ----------------------------------- #
"""
    Objetivo:
        Prepara a diretoria de saída para os ficheiros JSON.
    Args:
        cfg (MyConfiguration): Objeto de configuração do projeto
    Returns:
        str: Caminho completo da diretoria de output para ficheiros JSON
"""
def prepare_dir(cfg: MyConfiguration) -> str:
    log_and_print(cfg.path_log, "Preparar diretoria", "step")

    output_json_dir =   cfg.dir_02_ner_entities_json_stanza 

    #   Criar diretoria se não existir
    os.makedirs(output_json_dir, exist_ok=True) #   Diretoria para guardar ficheiros JSON
    
    message = f"Diretoria {output_json_dir} criada/verificada!"
    log_and_print(cfg.path_log, message, "normal")

    return output_json_dir

# -----------------------------------   ENTIDADES   ----------------------------------- #
"""
    Objetivo:
        Processa artigos JSON extraindo entidades nomeadas usando Stanza NLP.
            - Processa cada seção (título, resumo, texto) dos artigos
            - Extrai e conta entidades nomeadas
            - Armazena resultados em JSON e CSV
    Args:
        config (MyConfiguration): Configurações do projeto
        nlp (stanza.Pipeline): Pipeline do Stanza para processamento de NLP
"""
def process_articles(config: MyConfiguration, nlp: stanza.Pipeline) -> None:
    #   Obter configurações
    input_json_dir  =   config.dir_01_elt_articles_json
    output_json_dir =   config.dir_02_ner_entities_json_stanza
    output_csv_file =   config.path_02_ner_entities_csv_file_stanza
    path_log        =   config.path_log

    #   Obtendo artigos
    json_files  =   [f for f in os.listdir(input_json_dir) if f.endswith(".json")]
    message     =   f"\nProcessando {len(json_files)} artigos..."
    log_and_print(path_log, message, "info")

    entity_frequency    =   {}
    # entity_occurrences  =   {}  #   Para armazenar os artigos em que cada entidade aparece

    for file in tqdm(json_files, desc="Extraindo entidades"):
        with open(os.path.join(input_json_dir, file), "r", encoding="utf-8") as f:
            data = json.load(f)

        entities = {}
        sections = {"title": [], "abstract": [], "body_text": []}

        for section in ["title", "abstract", "body_text"]:
            if section in data["metadata"]:
                found, details = extract_entities(data["metadata"][section], nlp)
                sections[section] = details
                for k, v in found.items():
                    entities[k] = entities.get(k, 0) + v

        # Atualizar a frequência das entidades
        for entity, freq in entities.items():
            if entity not in entity_frequency:
                entity_frequency[entity] = {
                    "label": "UNKNOWN", 
                    "total_freq": 0, 
                    "num_articles": 0,
                    "articles": []  # Lista para armazenar os artigos
                }

            entity_frequency[entity]["total_freq"] += freq
            entity_frequency[entity]["num_articles"] += 1
            
            # Atualizando o rótulo da entidade a partir dos dados extraídos
            for section in ["title", "abstract", "body_text"]:
                for entity_detail in sections[section]:
                    if entity_detail["text"].lower() == entity:
                        entity_frequency[entity]["label"] = entity_detail["label"]
                        break
            entity_frequency[entity]["articles"].append(data["paper_id"])

        #   Salvar os dados processados em um novo arquivo JSON
        output_data =   save_json_entities(data, entities, sections, output_json_dir, file)
        output_data = {"id": data["paper_id"], "entities": entities, "sections": sections}

        with open(os.path.join(output_json_dir, file), "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=4, ensure_ascii=False)

    # Armazenando as frequências das entidades em CSV
    save_csv_entities(output_csv_file, entity_frequency)

    log_and_print(path_log, "Extração e gravação concluída!", "success")
    
    message =   f"Resultados salvos em: \nJSON: {output_json_dir} \nCSV: {output_csv_file}"
    log_and_print(path_log, message, "info")

"""
    Extrai entidades nomeadas do texto usando Stanza, incluindo suas posições.
    Retorna um dicionário de contagem de entidades e uma lista detalhada com as posições.
"""
"""
    Objetivo:
        Extrai entidades nomeadas do texto com suas posições e tipos.
    Args:
        text (str): Texto para análise
        nlp (stanza.Pipeline): Pipeline Stanza configurado
    Returns:
        Tuple[
            Dict[str, int],  # Contagem de entidades (texto_normalizado → frequência)
            List[Dict[str, Union[int, str]]]  # Detalhes das entidades
        ]
"""
def extract_entities(text: str, nlp: stanza.Pipeline) -> Tuple[Dict[str, int], List[Dict[str, Union[int, str]]]]:
    doc             =   nlp(text)
    entities        =   {}
    entity_details  =   []

    for ent in doc.ents:
        entity_text     =   ent.text.lower()
        entity_start    =   ent.start_char
        entity_end      =   ent.end_char

        # Atualizar contagem de entidades
        entities[entity_text]   =   entities.get(entity_text, 0) + 1

        # Armazenar detalhes da entidade
        entity_details.append({
            "start": entity_start,
            "end": entity_end,
            "text": ent.text,
            "label": ent.type  # Rótulo retirado da entidade
        })

    return entities, entity_details

# -------------------------------------   SAVE   -------------------------------------- #
"""
    Objetivo:
        Salva entidades extraídas em ficheiro JSON estruturado.
    Args:
        data (Dict): Dados originais do artigo
        entities (Dict): Entidades e contagens
        sections (Dict): Detalhes por seção (title/abstract/body_text)
        output_json_dir (str): Diretoria de destino
        file (str): Nome do ficheiro original
    Returns:
        Dict: Dados estruturados para serialização
"""
def save_json_entities(data: Dict, entities: Dict, sections: Dict, output_json_dir: str, file: str) -> Dict:
    output_data = {"id": data["paper_id"], "entities": entities, "sections": sections}

    with open(os.path.join(output_json_dir, file), "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=4, ensure_ascii=False)

    return output_data

"""
    Objetivo:
        Armazena estatísticas de entidades em ficheiro CSV.
    Args:
        output_csv (str): Caminho completo do ficheiro CSV de saída
        entity_frequency (Dict): Dados de frequência das entidades
    Estrutura do CSV:
        Colunas: Entity, Label, Num Articles, Total Frequency, Articles
"""          
def save_csv_entities(output_csv: str, entity_frequency: Dict) -> None:
    #   Verificar se o CSV já existe
    file_exists =   os.path.isfile(output_csv)  
        
    with open(output_csv, mode="w", newline="", encoding="utf-8") as file:
        #   Preparar para escrever
        writer  =   csv.writer(file, quoting=csv.QUOTE_MINIMAL)
        
        #   Escrever o cabeçalho
        writer.writerow(["Entity", "Label", "Num Articles", "Total Frequency", "Articles"])  # Cabeçalho do CSV

        for entity, data in entity_frequency.items():
            #   Criando uma string com os artigos nos quais a entidade aparece
            articles_list   =   ", ".join(data["articles"])
            #   Escrever conteudo
            writer.writerow([entity, data["label"], data["num_articles"], data["total_freq"], articles_list])


# ************************************************************************************* #
# ***********************************   MAIN        *********************************** #
# ************************************************************************************* #
def main() -> None:
    start   =   datetime.now()

    #   Obter configurações
    config  =   MyConfiguration.get_instance(ProjectPhase.NER)

    #   Criar diretoria de logs
    os.makedirs(config.dir_info_ner, exist_ok=True)

    #   Obter caminho para o ficheiro log
    config.set_path_log_and_init(config.path_log_ner_1_stanza, start)
    path_log    =   config.path_log

    log_and_print(path_log, "FASE 02 NER - Extração de Entidades", "title")
    
    log_and_print(path_log, "Preparando extração de entidades Stanza", "action")

    #   Preparar diretoria
    prepare_dir(config)

    #   Baixar modelo Stanza
    stanza.download("en", package="mimic", processors={"ner": "i2b2"})

    #   Carregar modelo biomédico do Stanza
    log_and_print(path_log, "Carregando modelo Stanza para NER Biomédico", "step")
    nlp =   stanza.Pipeline(lang="en", package="mimic", processors={"ner": "i2b2"}, use_gpu=True)

    log_and_print(path_log, "Extraindo de entidades Stanza", "action")
    #   Processando artigos
    process_articles(config, nlp)

    # Guardar Metadados
    metadata = f'Run: python action_1_extract_entities_stanza.py \n \
        Date: {datetime.now()} \n  \
        Duration: {datetime.now() - start} \n\
    '
    log_close(path_log, metadata)


# ************************************************************************************* #
# ***********************************   RUN         *********************************** #
# ************************************************************************************* #
if __name__ == "__main__":
    main()
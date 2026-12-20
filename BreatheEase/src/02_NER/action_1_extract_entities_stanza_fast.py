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
import os
import time
import json
import csv
import torch
from datetime import datetime
from typing import Dict, List, Tuple, Union

import stanza
from tqdm import tqdm

# ------------------------------------  IMPRESSÃO   ----------------------------------- #
from utils.u0_system.utils_0_1_prints import log_and_print, log_close

# ----------------------------------  CONFIGURAÇÕES   --------------------------------- #
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# ------------------------------------  DIRETORIAS  ----------------------------------- #
def prepare_dir(cfg: MyConfiguration) -> str:
    log_and_print(cfg.path_log, "Preparar diretoria", "step")
    output_json_dir = cfg.dir_02_ner_entities_json_stanza 
    os.makedirs(output_json_dir, exist_ok=True)
    message = f"Diretoria {output_json_dir} criada/verificada!"
    log_and_print(cfg.path_log, message, "normal")
    return output_json_dir

# -----------------------------------   ENTIDADES   ----------------------------------- #
def extract_entities(text: str, nlp: stanza.Pipeline) -> Tuple[Dict[str, int], List[Dict[str, Union[int, str]]]]:
    # Pular textos muito curtos
    if len(text.strip()) < 20:
        return {}, []
    
    # Dividir texto em chunks para evitar sobrecarga
    max_chars = 10000
    entities = {}
    entity_details = []
    
    for i in range(0, len(text), max_chars):
        chunk = text[i:i+max_chars]
        doc = nlp(chunk)
        chunk_offset = i
        
        for ent in doc.ents:
            entity_text = ent.text.lower()
            entities[entity_text] = entities.get(entity_text, 0) + 1
            
            entity_details.append({
                "start": ent.start_char + chunk_offset,
                "end": ent.end_char + chunk_offset,
                "text": ent.text,
                "label": ent.type
            })
    
    return entities, entity_details

def process_articles_sequential(config: MyConfiguration) -> None:
    input_json_dir = config.dir_01_elt_articles_json
    output_json_dir = config.dir_02_ner_entities_json_stanza
    output_csv_file = config.path_02_ner_entities_csv_file_stanza
    path_log = config.path_log

    json_files = [f for f in os.listdir(input_json_dir) if f.endswith(".json")]
    message = f"\nProcessando {len(json_files)} artigos sequencialmente..."
    log_and_print(path_log, message, "info")

    # Inicializar pipeline Stanza
    log_and_print(path_log, "Inicializando pipeline Stanza...", "info")
    
    # Verificar se o modelo já existe
    try:
        nlp = stanza.Pipeline(
            lang="en",
            processors='tokenize,ner',
            package={'ner': 'i2b2'},
            use_gpu=False,  # Forçar CPU para evitar problemas
            tokenize_batch_size=32,
            ner_batch_size=16,
            download_method=None  # Não tentar baixar automaticamente
        )
    except:
        log_and_print(path_log, "Baixando modelo Stanza...", "info")
        stanza.download("en", package="mimic", processors={"ner": "i2b2"})
        nlp = stanza.Pipeline(
            lang="en",
            processors='tokenize,ner',
            package={'ner': 'i2b2'},
            use_gpu=False,
            tokenize_batch_size=32,
            ner_batch_size=16
        )

    entity_frequency = {}
    processed_count = 0
    
    # Processar artigos em lotes para gerenciar memória
    batch_size = 100
    for i in range(0, len(json_files), batch_size):
        batch_files = json_files[i:i+batch_size]
        
        for file in tqdm(batch_files, desc=f"Processando Lote {i//batch_size + 1}/{(len(json_files)-1)//batch_size + 1}"):
            try:
                with open(os.path.join(input_json_dir, file), "r", encoding="utf-8") as f:
                    data = json.load(f)

                entities = {}
                sections = {"title": [], "abstract": [], "body_text": []}

                for section in ["title", "abstract", "body_text"]:
                    if section in data["metadata"] and data["metadata"][section].strip():
                        found, details = extract_entities(data["metadata"][section], nlp)
                        sections[section] = details
                        for k, v in found.items():
                            entities[k] = entities.get(k, 0) + v

                # Salvar resultado
                output_data = {
                    "id": data["paper_id"],
                    "entities": entities,
                    "sections": sections
                }
                
                with open(os.path.join(output_json_dir, file), "w", encoding="utf-8") as f:
                    json.dump(output_data, f, indent=4, ensure_ascii=False)
                
                # Atualizar estatísticas globais
                for entity, freq in entities.items():
                    if entity not in entity_frequency:
                        entity_frequency[entity] = {
                            "label": "UNKNOWN", 
                            "total_freq": 0, 
                            "num_articles": 0,
                            "articles": []
                        }

                    entity_frequency[entity]["total_freq"] += freq
                    entity_frequency[entity]["num_articles"] += 1
                    
                    # Atualizar rótulo se disponível
                    for section_name in ["title", "abstract", "body_text"]:
                        for entity_detail in sections[section_name]:
                            if entity_detail["text"].lower() == entity:
                                entity_frequency[entity]["label"] = entity_detail["label"]
                                break
                    
                    entity_frequency[entity]["articles"].append(data["paper_id"])
                
                processed_count += 1
                
                # Limpar memória a cada 100 artigos
                if processed_count % 100 == 0:
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
                    
            except Exception as e:
                log_and_print(path_log, f"Erro ao processar {file}: {str(e)}", "error")
                continue

        # Salvar checkpoint a cada lote
        save_csv_entities(output_csv_file, entity_frequency)
        log_and_print(path_log, f"Checkpoint salvo após processar {i + len(batch_files)} artigos", "info")

    # Salvar CSV final
    save_csv_entities(output_csv_file, entity_frequency)
    
    log_and_print(path_log, "Extração e gravação concluída!", "success")
    message = f"Resultados salvos em: \nJSON: {output_json_dir} \nCSV: {output_csv_file}"
    log_and_print(path_log, message, "info")

# -------------------------------------   SAVE   -------------------------------------- #
def save_csv_entities(output_csv: str, entity_frequency: Dict) -> None:
    with open(output_csv, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, quoting=csv.QUOTE_MINIMAL)
        writer.writerow(["Entity", "Label", "Num Articles", "Total Frequency", "Articles"])
        
        for entity, data in entity_frequency.items():
            # Limitar a lista de artigos para evitar células muito grandes
            articles_preview = ", ".join(data["articles"][:10])
            if len(data["articles"]) > 10:
                articles_preview += f" ... (+{len(data['articles']) - 10} mais)"
                
            writer.writerow([entity, data["label"], data["num_articles"], data["total_freq"], articles_preview])


# ************************************************************************************* #
# ***********************************   MAIN        *********************************** #
# ************************************************************************************* #
def main() -> None:
    start = datetime.now()

    # Obter configurações
    config = MyConfiguration.get_instance(ProjectPhase.NER)

    # Criar diretoria de logs
    os.makedirs(config.dir_info_ner, exist_ok=True)

    # Obter caminho para o ficheiro log
    config.set_path_log_and_init(config.path_log_ner_1_stanza, start)
    path_log = config.path_log

    log_and_print(path_log, "FASE 02 NER - Extração de Entidades", "title")
    log_and_print(path_log, "Preparando extração de entidades Stanza", "action")

    # Preparar diretoria
    prepare_dir(config)

    # Processar artigos sequencialmente
    log_and_print(path_log, "Extraindo entidades Stanza (sequencial)", "action")
    process_articles_sequential(config)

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
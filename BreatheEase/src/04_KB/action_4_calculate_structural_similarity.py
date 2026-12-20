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

import time
import os
import pandas as pd
import numpy as np
from datetime import datetime
from rdkit import Chem, DataStructs
from rdkit.Chem import rdMolDescriptors
import requests
import xml.etree.ElementTree as ET

from utils.u0_system.utils_0_1_prints  import log_and_print, log_only, log_close
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase
from utils.u4_kb.utils_4_1_database    import (
    check_database, wait_for_mysql,
    create_structuraltable, save_to_mysql,
    get_dbvalues, get_minmax, drop_duplicates
)
from utils.u4_kb.utils_4_2_dataset import save_metadata

pd.set_option('display.max_columns', None)
pd.options.display.max_rows = 999

# ------------------------------------------------------------------------------- #
#   User-Agent para as APIs
# ------------------------------------------------------------------------------- #
USER_AGENT  = "BreatheEaseScholar/1.0 (a45330@alunos.isel.pt; academic research)"
HEADERS     = {"User-Agent": USER_AGENT}


# ************************************************************************************* #
# ***********************************    CLASSES    *********************************** #
# ************************************************************************************* #

class MyFloat:
    """Resolve TypeError: 'float' object is not subscriptable em certas versões do RDKit."""
    def __init__(self, f):
        self.f = f
    def __getitem__(self, index):
        return self.f


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #

def check_network_connectivity(path_log: str) -> bool:
    """Testa conectividade de rede do container."""
    endpoints = [
        ("PubChem",  "https://pubchem.ncbi.nlm.nih.gov"),
        ("ChEBI",    "https://www.ebi.ac.uk"),
    ]
    any_ok = False
    for name, url in endpoints:
        try:
            r = requests.get(url, headers=HEADERS, timeout=8)
            log_and_print(path_log, f"Teste de rede [{name}]: HTTP {r.status_code} — OK", "success")
            any_ok = True
        except Exception as e:
            log_and_print(path_log, f"Teste de rede [{name}]: FALHOU — {e}", "error")
    return any_ok


def mol_from_smiles(path_log: str, smile: str):
    """Converte SMILES para objecto RDKit com sanitização robusta."""
    try:
        mol = Chem.MolFromSmiles(smile, sanitize=False)
        if mol is None:
            return None
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(
            mol,
            Chem.SanitizeFlags.SANITIZE_FINDRADICALS    |
            Chem.SanitizeFlags.SANITIZE_KEKULIZE         |
            Chem.SanitizeFlags.SANITIZE_SETAROMATICITY   |
            Chem.SanitizeFlags.SANITIZE_SETCONJUGATION   |
            Chem.SanitizeFlags.SANITIZE_SETHYBRIDIZATION |
            Chem.SanitizeFlags.SANITIZE_SYMMRINGS,
            catchErrors=True
        )
        return mol
    except Exception as e:
        log_only(path_log, f"Erro ao converter SMILES '{smile[:40]}': {e}", "error")
        return None


def calculate_structural_similarities(path_log: str, smile_pair: dict) -> dict:
    """Calcula Tanimoto (RDKit fingerprint) e Morgan (Dice) para um par de SMILES."""
    result = {'tanimoto': 0.0, 'morgan': 0.0}
    try:
        mol1 = mol_from_smiles(path_log, smile_pair['smile1'])
        mol2 = mol_from_smiles(path_log, smile_pair['smile2'])
        if mol1 is None or mol2 is None:
            return result
        fp1_rdk     = Chem.RDKFingerprint(mol1)
        fp2_rdk     = Chem.RDKFingerprint(mol2)
        result['tanimoto'] = MyFloat(round(DataStructs.TanimotoSimilarity(fp1_rdk, fp2_rdk), 7))[0]
        fp1_morgan  = rdMolDescriptors.GetMorganFingerprint(mol1, 2)
        fp2_morgan  = rdMolDescriptors.GetMorganFingerprint(mol2, 2)
        result['morgan'] = MyFloat(round(DataStructs.DiceSimilarity(fp1_morgan, fp2_morgan), 7))[0]
    except Exception as e:
        log_only(path_log, f"Erro no cálculo Tanimoto/Morgan: {e}", "error")
    return result


# ------------------------------------------------------------------------------- #
#   OBTENÇÃO DE SMILES VIA APIs (fallbacks)
# ------------------------------------------------------------------------------- #
def get_smiles_via_pubchem(chebi_id: str, timeout: int = 30) -> str:
    url = (
        f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/xref/RegistryID/"
        f"{chebi_id}/property/CanonicalSMILES,IsomericSMILES/JSON"
    )
    try:
        r = requests.get(url, headers=HEADERS, timeout=timeout)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        data = r.json()
        props = data.get('PropertyTable', {}).get('Properties', [])
        for prop in props:
            smiles = prop.get('CanonicalSMILES') or prop.get('IsomericSMILES')
            if smiles and smiles.strip():
                return smiles.strip()
    except Exception:
        return None
    return None


def get_smiles_via_chebi_rest(chebi_id: str, timeout: int = 30) -> str:
    url = f"https://www.ebi.ac.uk/webservices/chebi/2.0/getCompleteEntity?chebiId={chebi_id}"
    headers = {**HEADERS, "Accept": "application/xml"}
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for elem in root.iter():
            tag = elem.tag.split('}')[-1] if '}' in elem.tag else elem.tag
            if tag.lower() == 'smiles' and elem.text and elem.text.strip():
                return elem.text.strip()
    except Exception:
        return None
    return None


# ------------------------------------------------------------------------------- #
#   CACHE DE SMILES (leitura/escrita com logs)
# ------------------------------------------------------------------------------- #
def load_smiles_cache(cfg) -> dict:
    """Carrega o cache de SMILES do CSV (caminho vindo do config.ini)."""
    cache_path = cfg.smiles_cache_path
    if not os.path.exists(cache_path):
        log_and_print(cfg.path_log, f"Cache de SMILES não encontrado em {cache_path}.", "info")
        # Fallback opcional: tentar carregar chebi_complete.csv
        if os.path.exists(cfg.chebi_complete_path):
            log_and_print(cfg.path_log, f"Tentando carregar chebi_complete.csv de {cfg.chebi_complete_path}", "info")
            try:
                df_full = pd.read_csv(cfg.chebi_complete_path, sep='\t', low_memory=False)
                # Ajuste de colunas conforme o ficheiro real (exemplo)
                if 'CHEBI_ID' in df_full.columns and 'SMILES' in df_full.columns:
                    df_smiles = df_full[['CHEBI_ID', 'SMILES']].dropna()
                    cache = dict(zip("CHEBI:" + df_smiles['CHEBI_ID'].astype(str), df_smiles['SMILES']))
                    log_and_print(cfg.path_log, f"Carregados {len(cache)} SMILES do chebi_complete.csv", "success")
                    return cache
                else:
                    log_and_print(cfg.path_log, "chebi_complete.csv não tem as colunas esperadas (CHEBI_ID, SMILES)", "error")
            except Exception as e:
                log_and_print(cfg.path_log, f"Erro ao ler chebi_complete.csv: {e}", "error")
        return {}
    try:
        df = pd.read_csv(cache_path).dropna(subset=['chebi', 'smile'])
        cache = dict(zip(df['chebi'].astype(str), df['smile'].astype(str)))
        log_and_print(cfg.path_log, f"Cache de SMILES carregado: {len(cache)} entradas de {cache_path}", "success")
        return cache
    except Exception as e:
        log_and_print(cfg.path_log, f"Erro ao carregar cache: {e}", "error")
        return {}


def save_smiles_cache(cfg, cache: dict) -> None:
    """Guarda o cache de SMILES actualizado no CSV."""
    cache_path = cfg.smiles_cache_path
    try:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        df = pd.DataFrame(
            [{'chebi': k, 'smile': v} for k, v in cache.items()],
            columns=['chebi', 'smile']
        )
        df.to_csv(cache_path, index=False)
        log_and_print(cfg.path_log, f"Cache de SMILES guardado: {len(cache)} entradas em {cache_path}", "success")
    except Exception as e:
        log_and_print(cfg.path_log, f"Erro ao guardar cache: {e}", "error")


# ------------------------------------------------------------------------------- #
#   CLIENTE SOAP
# ------------------------------------------------------------------------------- #
def _try_create_soap_client(path_log):
    """Tenta criar cliente SOAP do bioservices, primeiro com HTTPS, depois HTTP."""
    try:
        from bioservices import ChEBI
    except ImportError:
        log_and_print(path_log, "bioservices não instalado. SOAP indisponível.", "error")
        return None

    https_url = "https://www.ebi.ac.uk/webservices/chebi/2.0/webservice?wsdl"
    original_url = ChEBI._url
    # Tentativa HTTPS
    try:
        ChEBI._url = https_url
        client = ChEBI()
        log_and_print(path_log, "Cliente SOAP ChEBI inicializado via HTTPS.", "success")
        return client
    except Exception as e_https:
        log_only(path_log, f"SOAP HTTPS falhou: {e_https}", "info")
        # Tentativa HTTP (fallback)
        try:
            ChEBI._url = original_url
            client = ChEBI()
            log_and_print(path_log, "Cliente SOAP ChEBI inicializado via HTTP.", "success")
            return client
        except Exception as e_http:
            log_and_print(path_log, f"SOAP indisponível (HTTPS: {e_https}, HTTP: {e_http}).", "error")
            return None


def get_smiles_for_ids(
    cfg,
    chebi_ids: list,
    smiles_cache: dict,
    network_ok: bool,
    soap_client,
    timeout: int = 30
) -> dict:
    """
    Obtém SMILES para uma lista de IDs ChEBI.
    Prioridade: cache -> SOAP -> PubChem -> ChEBI REST.
    """
    path_log = cfg.path_log
    results = {}
    total = len(chebi_ids)
    from_cache = 0
    from_soap = 0
    from_api = 0
    failed = 0

    for i, cid in enumerate(chebi_ids):
        # Normalizar formato
        if not isinstance(cid, str):
            cid = str(cid)
        if not cid.startswith('CHEBI:'):
            cid = 'CHEBI:' + cid.replace('CHEBI_', '')

        # 1. Cache
        if cid in smiles_cache:
            results[cid] = smiles_cache[cid]
            from_cache += 1
            continue

        if not network_ok and soap_client is None:
            failed += 1
            continue

        smiles = None

        # 2. SOAP
        if soap_client is not None:
            try:
                entity = soap_client.getCompleteEntity(cid)
                smiles = getattr(entity, 'smiles', None)
                if smiles:
                    from_soap += 1
                    log_only(path_log, f"  [{i+1}/{total}] {cid} — SOAP OK", "success")
            except Exception as e:
                log_only(path_log, f"  [{i+1}/{total}] {cid} — SOAP erro: {e}", "error")

        # 3. PubChem
        if not smiles and network_ok:
            try:
                smiles = get_smiles_via_pubchem(cid, timeout)
                if smiles:
                    from_api += 1
                    log_only(path_log, f"  [{i+1}/{total}] {cid} — PubChem OK", "success")
            except Exception:
                pass

        # 4. ChEBI REST
        if not smiles and network_ok:
            try:
                smiles = get_smiles_via_chebi_rest(cid, timeout)
                if smiles:
                    from_api += 1
                    log_only(path_log, f"  [{i+1}/{total}] {cid} — ChEBI REST OK", "success")
            except Exception:
                pass

        if smiles:
            results[cid] = smiles
            smiles_cache[cid] = smiles
        else:
            failed += 1

        # Rate limiting
        if network_ok or soap_client is not None:
            time.sleep(0.2)

    log_and_print(path_log,
        f"SMILES obtidos: {len(results)} (cache={from_cache}, SOAP={from_soap}, API={from_api}, falhou={failed})",
        "info" if len(results) > 0 else "error")
    return results


def flush_to_mysql(cfg, sim_df, cols_name, tablename, prefix):
    """Guarda um lote de resultados na tabela MySQL, removendo NaN e zeros."""
    if sim_df.empty:
        return
    sim_df = sim_df.dropna(subset=cols_name[2:])
    sim_df = sim_df.loc[(sim_df[cols_name[2:]] != 0).any(axis=1)]
    sim_df.reset_index(drop=True, inplace=True)
    if sim_df.empty:
        log_and_print(cfg.path_log, "DataFrame vazio após limpeza — nada a guardar.", "info")
        return
    save_to_mysql(
        cfg,
        sim_df.drop_duplicates(cols_name[:2], keep='first'),
        tablename,
        prefix
    )
    log_and_print(cfg.path_log, f"Guardadas {len(sim_df)} linhas em '{tablename}'.", "success")


def calculate_structural_sim(
    cfg,
    simtable: str,
    str_simtable: str,
    smiles_cache: dict,
    network_ok: bool,
    soap_client,
    minid: int = None,
    chunk_size: int = None
) -> None:
    """Lê pares da tabela de similaridade semântica e calcula Tanimoto+Morgan."""
    path_log = cfg.path_log
    cols_name = ["comp_1", "comp_2", "sim_tanimoto", "sim_morgan"]
    prefix = 'CHEBI:'

    log_and_print(path_log, f"Ler '{simtable}' (minid={minid}, chunk={chunk_size})", "normal")
    chebi_df = get_dbvalues(cfg, simtable, minid, chunk_size)

    if chebi_df is None or chebi_df.empty:
        log_and_print(path_log, "Sem dados neste intervalo.", "info")
        return

    # Converter para inteiro e adicionar prefixo CHEBI:
    chebi_df[cols_name[:2]] = chebi_df[cols_name[:2]].astype('int')
    chebi_df[cols_name[0]] = prefix + chebi_df[cols_name[0]].astype(str)
    chebi_df[cols_name[1]] = prefix + chebi_df[cols_name[1]].astype(str)
    chebi_df = chebi_df[chebi_df[cols_name[0]] != chebi_df[cols_name[1]]].reset_index(drop=True)
    log_and_print(path_log, f"Pares lidos: {len(chebi_df)}", "info")

    # IDs únicos
    chebi_unique = pd.concat(
        [chebi_df[cols_name[0]], chebi_df[cols_name[1]]], ignore_index=True
    ).drop_duplicates().reset_index(drop=True).tolist()
    log_and_print(path_log, f"IDs únicos: {len(chebi_unique)}", "info")

    # Dividir em sub-lotes
    sub_batch = 50
    id_batches = [chebi_unique[i:i + sub_batch] for i in range(0, len(chebi_unique), sub_batch)]

    sim_df = pd.DataFrame(columns=cols_name)
    batch_count = 0

    for idx, id_batch in enumerate(id_batches):
        log_and_print(path_log, f"Sub-lote {idx+1}/{len(id_batches)} ({len(id_batch)} IDs)", "normal")
        batch_smiles = get_smiles_for_ids(cfg, id_batch, smiles_cache, network_ok, soap_client, timeout=30)

        if not batch_smiles:
            log_and_print(path_log, "Nenhum SMILES neste sub-lote.", "info")
            continue

        chebi_smile = pd.DataFrame([{'chebi': k, 'smile': v} for k, v in batch_smiles.items()])
        valid_ids = set(batch_smiles.keys())
        filt = chebi_df[
            chebi_df[cols_name[0]].isin(valid_ids) &
            chebi_df[cols_name[1]].isin(valid_ids)
        ].reset_index(drop=True)

        if filt.empty:
            log_and_print(path_log, "Nenhum par com ambos os SMILES disponíveis.", "info")
            continue

        # Associar SMILES aos pares
        df2 = pd.merge(filt, chebi_smile, left_on='comp_1', right_on='chebi', how='left').drop('chebi', axis=1)
        df2 = pd.merge(df2, chebi_smile, left_on='comp_2', right_on='chebi', how='left').drop('chebi', axis=1)
        df2 = df2.rename(columns={'smile_x': 'smile1', 'smile_y': 'smile2'})
        df2 = (df2[['comp_1', 'comp_2', 'smile1', 'smile2']]
               .drop_duplicates(['comp_1', 'comp_2'])
               .dropna(subset=['smile1', 'smile2'])
               .reset_index(drop=True))

        log_and_print(path_log, f"Pares a calcular: {len(df2)}", "info")

        for i in range(df2.shape[0]):
            sp = {'smile1': df2['smile1'].iloc[i], 'smile2': df2['smile2'].iloc[i]}
            ss = calculate_structural_similarities(path_log, sp)
            pair = pd.DataFrame([{
                'comp_1': df2[cols_name[0]].iloc[i],
                'comp_2': df2[cols_name[1]].iloc[i],
                'sim_tanimoto': ss['tanimoto'],
                'sim_morgan': ss['morgan']
            }])
            sim_df = pd.concat([sim_df, pair], ignore_index=True)
            batch_count += 1

            if batch_count >= 500:
                flush_to_mysql(cfg, sim_df, cols_name, str_simtable, prefix)
                sim_df = pd.DataFrame(columns=cols_name)
                batch_count = 0
                time.sleep(0.5)

    if not sim_df.empty:
        flush_to_mysql(cfg, sim_df, cols_name, str_simtable, prefix)


# ************************************************************************************* #
# *************************************   MAIN    ************************************* #
# ************************************************************************************* #
def main():
    start = datetime.now()
    cfg = MyConfiguration.get_instance(ProjectPhase.KB)
    os.makedirs(cfg.dir_info_kb, exist_ok=True)
    cfg.set_path_log_and_init(cfg.path_log_kb_4_structural, start)
    path_log = cfg.path_log

    log_and_print(path_log, "FASE 04 KB - Similaridade Estrutural ChEBI", "title")

    if 'chebi' not in cfg.active_lexicons:
        log_and_print(path_log, "CHEBI não está em active_lexicons no config.ini.", "error")
        return

    # Teste de conectividade
    log_and_print(path_log, "A testar conectividade de rede...", "normal")
    network_ok = check_network_connectivity(path_log)
    if not network_ok:
        log_and_print(path_log, "AVISO: Sem acesso à internet. Serão usados apenas SMILES do cache local.", "warning")

    # Cache de SMILES
    smiles_cache = load_smiles_cache(cfg)
    cache_loaded = len(smiles_cache) > 0

    # Cliente SOAP (apenas se houver rede)
    soap_client = None
    if network_ok:
        try:
            soap_client = _try_create_soap_client(path_log)
        except Exception as e:
            log_and_print(path_log, f"Erro ao criar cliente SOAP: {e}", "error")

    if not network_ok and not cache_loaded and soap_client is None:
        log_and_print(path_log, "Sem rede, sem SOAP e sem cache — impossível obter SMILES. A terminar.", "error")
        return

    # MySQL
    if not wait_for_mysql(cfg):
        log_and_print(path_log, "Falha na conexão ao MySQL.", "error")
        return
    check_database(cfg)

    onto = 'chebi'
    old_table = '_'.join([cfg.tablename, onto])
    new_table = '_'.join(['similarity_structural', onto])
    log_and_print(path_log, f"Tabela origem: {old_table} | Tabela destino: {new_table}", "info")
    create_structuraltable(cfg, new_table)

    chunk_size = 1000
    minmax = get_minmax(cfg, old_table)
    if minmax is None or minmax.get('min') is None:
        log_and_print(path_log, f"Tabela '{old_table}' vazia. Execute a action_1 primeiro.", "error")
        return

    minid = 1
    maxid = minmax['max']
    log_and_print(path_log, f"IDs na tabela origem: {minid} → {maxid} (chunk={chunk_size})", "info")

    current_id = minid
    while current_id <= maxid:
        log_and_print(path_log, f"Chunk: {current_id} → {current_id + chunk_size - 1}", "normal")
        calculate_structural_sim(
            cfg, old_table, new_table,
            smiles_cache, network_ok, soap_client,
            current_id, chunk_size
        )
        current_id += chunk_size
        time.sleep(0.5)

    # Guardar cache actualizado
    if network_ok or cache_loaded:
        save_smiles_cache(cfg, smiles_cache)

    # Remover duplicados
    log_and_print(path_log, "A remover duplicados...", "normal")
    drop_duplicates(cfg, new_table)

    log_and_print(path_log, "Similaridade estrutural calculada com SUCESSO!", "success")

    metadata = (
        f"Run: action_4_calculate_structural_similarity.py (v7.0)\n"
        f"Data: {datetime.now()}\n"
        f"Duração: {datetime.now() - start}\n"
        f"Tabela origem: {old_table}\n"
        f"Tabela destino: {new_table}\n"
        f"Cache SMILES: {cfg.smiles_cache_path} ({len(smiles_cache)} entradas)\n"
        f"Acesso à rede: {'Sim' if network_ok else 'Não'}\n"
    )
    save_metadata(cfg.path_04_kb_info, metadata)
    log_close(path_log, metadata)


if __name__ == "__main__":
    main()
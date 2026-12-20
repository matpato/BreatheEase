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
import os           #   Fornece funcionalidades para interagir com o sistema de arquivos e variáveis de ambiente
import sys          #   Fornece acesso a variáveis e funções do interpretador Python
import shutil       #   Oferece operações de alto nível em ficheiros (cópia, movimento, remoção)
import subprocess   #   Permite executar comandos do sistema/subprocessos diretamente a partir do código Python
import traceback    #   Facilita o rastreio e tratamento de exceções com detalhes completos do stack trace

#   Acesso a dados biomédicos e NCBI
import merpy    #   Biblioteca especializada para processamento de texto biomédico e reconhecimento de entidades

#   Tipagem estática e padrões avançados
from typing import List #   Tipos para anotações estáticas e documentação:
                        #   - Estruturas de dados tipadas

# ------------------------------------ IMPRESSÃO ------------------------------------ #
from utils.u0_system.utils_0_1_prints import log_and_print


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# ---------------------------------------  GAWK  -------------------------------------- #

"""
    Objetivo:
        Verifica se o gawk está instalado no sistema e tenta instalá-lo caso não esteja.
    Args:
        path_log (str): Caminho do arquivo de log para registro de operações.
    Returns:
        bool: True se o gawk está instalado, False caso contrário.
"""
def check_gawk_installed(path_log: str) -> bool:
    try:
        subprocess.run(["gawk", "--version"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        log_and_print(path_log, "gawk instalado", "success")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        log_and_print(path_log, "gawk não instalado", "error")
        install_gawk(path_log)
        return False

"""
    Objetivo:
        Instala o utilitário gawk usando o gerenciador de pacotes apt-get.
    Args:
        path_log (str): Caminho do arquivo de log para registro de operações.
    Returns:
        bool: True se a instalação foi bem-sucedida, False caso contrário.
"""
def install_gawk(path_log: str) -> bool:
    try:
        log_and_print(path_log, "instalando gawk...", "normal")
        subprocess.run(["apt-get", "update"], check=True)
        subprocess.run(["apt-get", "install", "-y", "gawk"], check=True)
        log_and_print(path_log, "gawk instalado", "success")
        return True
    except subprocess.CalledProcessError as e:
        message =   f"Erro ao instalar gawk: {e}"
        log_and_print(path_log, message, "error")
        return False

# --------------------------------------  MERPY  -------------------------------------- #
"""
    Objetivo:
        Realiza o download e processamento de léxicos biomédicos usando o framework MERPy.
    Args:
        path_log (str): Caminho do arquivo de log para registro de operações.
"""
""" 
def merpy_download(path_log: str) -> None:
    log_and_print(path_log, "Iniciando download de léxicos", "normal")
    try:
        merpy.download_mer()

        lexicons = [
            #   Doença (DOID)
            ("doid", "http://purl.obolibrary.org/obo/doid.owl"),
            #   Phenotype Ontology (HPO)
            ("hpo", "http://purl.obolibrary.org/obo/hp.owl"),
            #   Química (ChEBI)
            ("chebi", "http://purl.obolibrary.org/obo/chebi/chebi_lite.owl"),
            #   Gene Ontology (GO)
            ("go", "http://purl.obolibrary.org/obo/go.owl"),
            #   Human Phenotype Ontology (HP)
            ("hp", "http://purl.obolibrary.org/obo/hp.owl"),
            #   Medical Subject Headings (MeSH)
            #("mesh", "https://nlmpubs.nlm.nih.gov/projects/mesh/MESH_FILES/owl/mesh.owl")
            #   DrugBank (pode precisar de URL alternativo)
            #("drugbank", "https://go.drugbank.com/releases/latest#open-data")
        ]

        for name, url in lexicons:
            message =   f"Baixando e processando {name}..."
            log_and_print(path_log, message, "info")
            merpy.download_lexicon(url, name, ltype="owl")
            merpy.process_lexicon(name, ltype="owl")
            merpy.delete_obsolete(name)
            if name in ["hpo", "chebi"]:
                merpy.delete_entity("protein", name)
            if name == "chebi":
                merpy.delete_entity("polypeptide chain", name)
                merpy.delete_entity("one", name)

    except Exception:
        log_and_print(path_log, "Problema durante download/processamento dos léxicos:", "error")
        traceback.print_exc()
        sys.exit(1) 
"""

def merpy_download(path_log: str) -> None:
    log_and_print(path_log, "Iniciando download de léxicos", "normal")
    
    # Diretório de dados do Merpy
    merpy_base = os.path.dirname(merpy.__file__)
    merpy_data_dir = os.path.join(merpy_base, 'MER', 'data')
    log_and_print(path_log, f"Diretório de dados do Merpy: {merpy_data_dir}", "info")
    
    # Lista de léxicos com nome e URL
    lexicons = [
        ("doid", "http://purl.obolibrary.org/obo/doid.owl"),
        ("hpo",  "http://purl.obolibrary.org/obo/hp.owl"),
        ("chebi","http://purl.obolibrary.org/obo/chebi/chebi_lite.owl"),
        ("go",   "http://purl.obolibrary.org/obo/go.owl"),
        ("hp",   "http://purl.obolibrary.org/obo/hp.owl"),
    ]

    for name, url in lexicons:
        log_and_print(path_log, f"Baixando e processando {name}...", "info")
        
        # Caminho completo para o arquivo OWL no diretório de dados
        filename = os.path.join(merpy_data_dir, f"{name}.owl")
        
        # Download com wget
        try:
            subprocess.run(["wget", "-O", filename, url], check=True, capture_output=True)
            log_and_print(path_log, f"Download de {name} concluído com wget.", "success")
        except subprocess.CalledProcessError as wget_err:
            log_and_print(path_log, f"Falha no download com wget: {wget_err}", "error")
            continue

        # Processar o léxico (gera os arquivos *_data.txt, *_lexicon.txt)
        try:
            merpy.process_lexicon(name, ltype="owl")
            log_and_print(path_log, f"Processamento de {name} concluído.", "success")
        except Exception as e:
            log_and_print(path_log, f"Erro no processamento de {name}: {e}", "error")
            continue

        # Verificar se os arquivos de dados foram criados
        data_file = os.path.join(merpy_data_dir, f"{name}_data.txt")
        lexicon_file = os.path.join(merpy_data_dir, f"{name}_lexicon.txt")
        if os.path.exists(data_file) and os.path.exists(lexicon_file):
            log_and_print(path_log, f"Arquivos de dados para {name} criados com sucesso.", "success")
        else:
            log_and_print(path_log, f"ATENÇÃO: Arquivos de dados para {name} não encontrados após processamento.", "warning")
            # listar conteúdo do diretório para depuração
            files = os.listdir(merpy_data_dir)
            log_and_print(path_log, f"Arquivos em {merpy_data_dir}: {files}", "info")

        # Limpeza opcional (ignorar erros)
        try:
            merpy.delete_obsolete(name)
        except Exception as e:
            log_and_print(path_log, f"Aviso: delete_obsolete falhou para {name}: {e}", "warning")

        if name in ["hpo", "chebi"]:
            try:
                merpy.delete_entity("protein", name)
            except Exception as e:
                log_and_print(path_log, f"Aviso: delete_entity('protein', {name}) falhou: {e}", "warning")

        if name == "chebi":
            try:
                merpy.delete_entity("polypeptide chain", name)
                merpy.delete_entity("one", name)
            except Exception as e:
                log_and_print(path_log, f"Aviso: delete_entity para chebi falhou: {e}", "warning")

    # Listar léxicos carregados
    log_and_print(path_log, "Léxicos disponíveis no Merpy:", "info")
    merpy.show_lexicons()

"""
    Objetivo:
        Inspeciona o diretório de instalação do MERPy para identificar arquivos de léxicos.
    Args:
        path_log (str): Caminho do arquivo de log para registro de operações.
    Returns:
        List[str]: Lista de caminhos completos para os arquivos de léxicos identificados.
"""
def merpy_inspect(path_log: str) -> List[str]:
    log_and_print(path_log, "Iniciando inspeção de léxicos", "normal")

    # Diretoria base da instalação do módulo merpy
    merpy_base  =   os.path.dirname(merpy.__file__)
    
    #   print(f"[DEBUG] merpy.__file__ = {merpy.__file__}")
    info_sms    =   f"Diretório base do MERPY = {merpy_base}"
    log_and_print(path_log, info_sms, "info")

    log_and_print(path_log, "\nConteúdo do diretório base do MERPY:", "info")
    lexicon_candidates  =   []
    for root, dirs, files in os.walk(merpy_base):
        for file in files:
            full_path = os.path.join(root, file)
            message = f" - {full_path}"
            # print(" -", full_path)
            log_and_print(path_log, message, "normal")
            if file.endswith("_data.txt") or file.endswith("_lexicon.txt") or file.endswith(".owl"):
                lexicon_candidates.append(full_path)

    return lexicon_candidates

"""
    Objetivo:
        Copia arquivos de léxicos do MERPy para um diretório de destino especificado.
    Args:
        path_log (str): Caminho do arquivo de log para registro de operações.
        dest_dir (str): Diretório de destino para cópia dos arquivos.
        lexicon_candidates (List[str]): Lista de caminhos de origem dos arquivos a serem copiados.
"""
def merpy_copy_ontologies(path_log: str, dest_dir: str, lexicon_candidates: List[str]) -> None:
    #dest_dir = "/app/data/mer_lexicons"
    os.makedirs(dest_dir, exist_ok=True)

    # print(f"\n[INFO] Copiando {len(lexicon_candidates)} arquivos relevantes para {dest_dir}")
    message =   f"\nCopiando {len(lexicon_candidates)} arquivos relevantes para {dest_dir}"
    log_and_print(path_log, message, "info")
    
    for lex in lexicon_candidates:
        try:
            shutil.copy(lex, dest_dir)

            # print(" ✓ Copiado:", os.path.basename(lex))
            message_success =   f"Copiado: {os.path.basename(lex)}"
            log_and_print(path_log, message_success, "success")

        except Exception as e:
            print(" Erro ao copiar", lex, "→", e)
            message_error   =   f"Falha ao copiar {lex} → {e}"
            log_and_print(path_log, message_error, "error")

    # print("\n[INFO] Arquivos finais disponíveis em", dest_dir)
    message_info    =   f"Arquivos finais disponíveis em {dest_dir}"
    log_and_print(path_log, message_info, "info")
    # print("       Conteúdo:")
    log_and_print(path_log, "       Conteúdo:", "normal")
    for f in os.listdir(dest_dir):
        # print(" -", f)
        message_f   =   f" - {f}"
        log_and_print(path_log, message_f, "normal")

"""
    Objetivo:
        Testa a recuperação de entidades em léxicos MERPy usando termos de exemplo.
    Args:
        path_log (str): Caminho do arquivo de log para registro de operações.
        lexicons (List[str]): Nomes dos léxicos a serem testados.
        test_terms (List[str]): Termos de exemplo para verificação nos léxicos.
"""
def merpy_test(path_log: str, lexicons: List[str], test_terms: List[str]) -> None:
    #test_terms = ["pneumonia","asthma","bronchitis","respiratory disease","covid-19","lung disease"]
    #lexicons = ["doid","hpo","chebi","go"]

    for lx in lexicons:
        # print(f"== Verificando lexicon {lx} ==")
        message =   f"== Verificando lexicon {lx} =="
        log_and_print(path_log, message, "normal")

        try:
            for term in test_terms:
                ents = merpy.get_entities(term, lx)

                # print(f" {term}: {len(ents)} entidades")
                message_ent =   f" {term}: {len(ents)} entidades"
                log_and_print(path_log, message_ent, "normal")

        except Exception as e:
            # print("Erro:", e)
            message_error   =   f"{e}"
            log_and_print(path_log, message_error, "error")
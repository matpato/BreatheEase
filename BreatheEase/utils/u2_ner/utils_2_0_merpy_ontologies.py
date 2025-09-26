#########################################################################################
#                                                                                       #
#   @author:    Fábio Rainho                                                            #
#   @email:     a45330@alunos.isel.pt                                                   #
#   @date:      23 MAR 2025                                                             #
#   @version:   1.0                                                                     #
#                                                                                       #
#   ISEL                                                                                #
#                                                                                       #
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
            print(" ⚠️ Erro ao copiar", lex, "→", e)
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
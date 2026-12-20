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
import os
import sys
import shutil
import subprocess
import traceback
from typing import List
import merpy
from utils.u0_system.utils_0_1_prints import log_and_print

# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
def check_gawk_installed(path_log: str) -> bool:
    try:
        subprocess.run(["gawk", "--version"], check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        log_and_print(path_log, "gawk instalado", "success")
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        log_and_print(path_log, "gawk não instalado", "error")
        return install_gawk(path_log)

def install_gawk(path_log: str) -> bool:
    try:
        log_and_print(path_log, "instalando gawk...", "normal")
        subprocess.run(["apt-get", "update"], check=True)
        subprocess.run(["apt-get", "install", "-y", "gawk"], check=True)
        log_and_print(path_log, "gawk instalado", "success")
        return True
    except subprocess.CalledProcessError as e:
        log_and_print(path_log, f"Erro ao instalar gawk: {e}", "error")
        return False

def is_lexicon_available(lexicon: str) -> bool:
    try:
        # Testa com uma string pequena para verificar se o léxico está carregado
        merpy.get_entities("test", lexicon)
        return True
    except:
        return False

def merpy_download(path_log: str) -> None:
    log_and_print(path_log, "Iniciando download de léxicos", "normal")
    try:
        # Download apenas dos léxicos essenciais
        lexicons = [
            ("doid", "http://purl.obolibrary.org/obo/doid.owl"),
            ("hpo", "http://purl.obolibrary.org/obo/hp.owl"),
        ]

        for name, url in lexicons:
            if is_lexicon_available(name):
                log_and_print(path_log, f"Léxico {name} já disponível", "info")
                continue
                
            log_and_print(path_log, f"Baixando {name}...", "info")
            merpy.download_lexicon(url, name, ltype="owl")
            merpy.process_lexicon(name, ltype="owl")
            merpy.delete_obsolete(name)

    except Exception:
        log_and_print(path_log, "Erro durante download dos léxicos:", "error")
        traceback.print_exc()
        sys.exit(1)

def merpy_inspect(path_log: str) -> List[str]:
    log_and_print(path_log, "Inspecionando léxicos", "normal")
    merpy_base = os.path.dirname(merpy.__file__)
    lexicon_candidates = []
    
    for root, dirs, files in os.walk(merpy_base):
        for file in files:
            if file.endswith(("_data.txt", "_lexicon.txt", ".owl")):
                lexicon_candidates.append(os.path.join(root, file))
    
    return lexicon_candidates

def merpy_copy_ontologies(path_log: str, dest_dir: str, lexicon_candidates: List[str]) -> None:
    os.makedirs(dest_dir, exist_ok=True)
    
    for lex in lexicon_candidates:
        try:
            shutil.copy(lex, dest_dir)
            log_and_print(path_log, f"Copiado: {os.path.basename(lex)}", "success")
        except Exception as e:
            log_and_print(path_log, f"Erro ao copiar {lex}: {e}", "error")

def merpy_test(path_log: str, lexicons: List[str], test_terms: List[str]) -> None:
    for lx in lexicons:
        log_and_print(path_log, f"Testando lexicon {lx}", "normal")
        try:
            for term in test_terms:
                ents = merpy.get_entities(term, lx)
                log_and_print(path_log, f"{term}: {len(ents)} entidades", "normal")
        except Exception as e:
            log_and_print(path_log, f"Erro no teste {lx}: {e}", "error")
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
import re
from typing import List, Optional

# ------------------------------------------------------------------------------------- #
def load_blacklist(lexicon: str, blacklist_dir: str) -> List[str]:
    """
    Carrega a lista de palavras a ignorar para um determinado léxico.
    Args:
        lexicon (str): Nome do léxico (ex: 'doid', 'hp', 'go', 'chebi').
        blacklist_dir (str): Diretório onde estão os ficheiros de blacklist.
    Returns:
        List[str]: Lista de palavras (em minúsculas) a remover.
    """
    filename = os.path.join(blacklist_dir, f"{lexicon}.txt")
    words = []
    if os.path.isfile(filename):
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                word = line.strip()
                if word and not word.startswith('#'):  # ignorar comentários
                    words.append(word.lower())
    return words

# ------------------------------------------------------------------------------------- #
def filter_text_with_blacklist(text: str, lexicon: str, blacklist_dir: str) -> str:
    """
    Remove do texto as palavras que estão na blacklist do léxico especificado.
    Args:
        text (str): Texto original.
        lexicon (str): Nome do léxico (ex: 'doid', 'hp', 'go', 'chebi').
        blacklist_dir (str): Diretório onde estão os ficheiros de blacklist.
    Returns:
        str: Texto filtrado.
    """
    if not text:
        return text

    blacklist = load_blacklist(lexicon, blacklist_dir)
    if not blacklist:
        return text

    # Construir uma expressão regular que case com qualquer palavra da blacklist
    # Usa limites de palavra (\b) para evitar substituições parciais.
    pattern = r'\b(' + '|'.join(re.escape(word) for word in blacklist) + r')\b'
    # Substituir por um espaço (para manter a separação)
    filtered = re.sub(pattern, ' ', text, flags=re.IGNORECASE)
    # Remover espaços extras
    filtered = re.sub(r'\s+', ' ', filtered).strip()
    return filtered
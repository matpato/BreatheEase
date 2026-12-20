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
import os                   #   Fornece funcionalidades para interagir com o sistema de arquivos e variáveis de ambiente
import sys                  #   Fornece acesso a variáveis e funções do interpretador Python
from pathlib import Path    #   Fornece uma interface orientada a objetos para manipulação de caminhos de arquivos e diretorias

#   Manipulação de tempo e datas
from datetime import datetime   #   Fornece classes para manipulação avançada de datas e horas

#   Gestão de fluxos e contexto
import io           #   Utilitários para manipulação de fluxos de I/O
import contextlib   #   Auxilia na criação e gestão de contextos runtime

#   Introspecção e metaprogramação
import pkg_resources    #   Permite acessar informações sobre pacotes instalados (versão, dependências, recursos)

#   Tipagem estática e padrões avançados
from typing import Any, Optional, Callable, Dict    #   Tipos para anotações estáticas e documentação

#   Processamento de texto e padrões
import re   #   Operações avançadas com expressões regulares

# ------------------------------------  DIRETORIAS  ----------------------------------- #
from utils.u0_system.utils_0_0_system import get_project_root_dir


# ************************************************************************************* #
# ***********************************   VARIABLES   *********************************** #
# ************************************************************************************* #
HEADER_WIDTH_FULL   =   93  #   Largura total do cabeçalho principal para títulos e seções importantes
WIDTH_LARGE         =   163 #   Largura máxima para linhas de ação principais e separadores grandes
WIDTH_MEDIUM        =   93  #   Largura média para seções intermediárias e subtítulos
WIDTH_SMALL         =   55  #   Largura mínima para passos individuais e detalhes específicos
SYMBOL_ACTION       =   '*' #   Caractere usado para delimitar ações principais e títulos importantes
SYMBOL_STEP         =   '-' #   Caractere usado para delimitar passos individuais e sub-ações

SYMBOL_LOG              =   '='         #   Caractere usado para delimitar inicio e fim de logs
ENABLE_LOG_DECORATION   =   False                   #   Se True, adiciona timestamp e separador
# ENABLE_LOG_DECORATION   =   True                    #   Se True, adiciona timestamp e separador
# DISPLAY_USE_RECAPTURE   =   False                   #   Se True, reexecuta função original ao exibir (mantém cores)
DISPLAY_USE_RECAPTURE   =   True                    #   Se True, reexecuta função original ao exibir (mantém cores)
# LOG_SEPARATOR           =   '-' * 40                #   Separador no log
LOG_SEPARATOR           =   '-' * HEADER_WIDTH_FULL #   Separador no log



# ************************************************************************************* #
# ***********************************    CLASSES    *********************************** #
# ************************************************************************************* #
#   Códigos ANSI para cores e formatação
class Colors:
    #   Reset
    RESET   =   '\033[0m'
    
    #   Formatação
    BOLD        =   '\033[1m'
    DIM         =   '\033[2m'
    UNDERLINE   =   '\033[4m'
    
    #   Cores de texto
    BLACK   =   '\033[30m'
    RED     =   '\033[31m'
    GREEN   =   '\033[32m'
    YELLOW  =   '\033[33m'
    BLUE    =   '\033[34m'
    MAGENTA =   '\033[35m'
    CYAN    =   '\033[36m'
    WHITE   =   '\033[37m'
    
    #   Cores combinadas com negrito
    BOLD_RED        =   '\033[1;31m'
    BOLD_GREEN      =   '\033[1;32m'
    BOLD_YELLOW     =   '\033[1;33m'
    BOLD_BLUE       =   '\033[1;34m'
    BOLD_MAGENTA    =   '\033[1;35m'
    BOLD_CYAN       =   '\033[1;36m'
    BOLD_WHITE      =   '\033[1;37m'


# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# ------------------------------------  MENSAGENS  ------------------------------------ #
"""
    Objetivo:
        Escreve uma mensagem informativa em ciano.
    Args:
        message (str): Texto da mensagem informativa.
"""
def print_line_info(message: str) -> None:
    print(f"{Colors.BOLD_CYAN}INFO:{Colors.RESET}{Colors.CYAN} {message}{Colors.RESET}")

"""
    Objetivo:
        Escreve uma mensagem de sucesso em verde negrito.
    Args:
        message (str): Texto da mensagem de sucesso.
"""
def print_line_success(message: str) -> None:
    print(f"{Colors.BOLD_GREEN}✓ SUCESSO:{Colors.RESET}{Colors.GREEN} {message}{Colors.RESET}")

"""
    Objetivo:
        Escreve uma mensagem de aviso em amarelo negrito.
    Args:
        message (str): Texto da mensagem de aviso.
    """
def print_line_warning(message: str) -> None:
    print(f"{Colors.BOLD_YELLOW}⚠ AVISO:{Colors.RESET}{Colors.YELLOW} {message}{Colors.RESET}")

"""
    Objetivo:
        Escreve uma mensagem de erro em vermelho negrito para stderr.
    Args:
        message (str): Texto da mensagem de erro.
    """
def print_line_error(message: str) -> None:
    print(f"{Colors.BOLD_RED}✖ ERRO:{Colors.RESET}{Colors.RED} {message}{Colors.RESET}", file=sys.stderr)


"""
    Objetivo:
        Escreve uma linha de cabeçalho formatada com cor azul negrito.
    Args:
        word (str): Texto a ser exibido.
        symbol (str): Símbolo para as bordas.
        width (int): Largura total da linha.
"""
def print_line_header(word: str, symbol: str, width: int) -> None:
    #   Obter texto da linha
    line_content    =   f' {word} '
    width_content   =   len(line_content)

    #   Verificar conteúdo
    if width_content > width:
        print_line_error("A palavra é muito longa para a largura definida.")
        raise ValueError("A palavra é muito longa para a largura definida.")
    
    #   Preparar linha
    remaining_space =   width - width_content
    line_left       =   remaining_space // 2
    line_right      =   remaining_space - line_left

    #   Montar texto da linha
    line    =   (symbol * line_left +
                 line_content +
                 symbol * line_right)

    #   Aplicar cor azul negrito
    print(f"{Colors.BOLD_BLUE}{line}{Colors.RESET}")

"""
    Objetivo:
        Escreve o título do projeto em azul negrito.
    Args:
        title (str): Texto do título.
"""
def print_title(title: str) -> None:
    #   Linha superior decorativa
    print(f"{Colors.BOLD_BLUE}{SYMBOL_ACTION * WIDTH_LARGE}{Colors.RESET}")
    #   Texto centra
    print_action(title)
    #   Linha inferior decorativa
    print(f"{Colors.BOLD_BLUE}{SYMBOL_ACTION * WIDTH_LARGE}{Colors.RESET}")

"""
    Objetivo:
        Escreve uma linha para indicar a ação a realizar em azul negrito.
    Args:
        word (str): Texto da ação.
"""
def print_action(word: str) -> None:
    #   Usa print_line para criar a linha formatada
    print_line_header(word, SYMBOL_ACTION, WIDTH_LARGE)

"""
    Objetivo:
        Escreve uma linha para indicar o passo a realizar em azul negrito.
    Args:
        word (str): Texto do passo.
"""  
def print_step(word: str) -> None:
    #   Usa print_line para criar a linha formatada
    print_line_header(word, SYMBOL_STEP, WIDTH_SMALL)

# -------------------------------------  REGISTO  ------------------------------------- #
"""
    Objetivo:
        Inicia o ficheiro que guarda os logs.  
    Args:
        path: Caminho do diretoria onde será criado o log
        start_time: Timestamp de início
    Returns:
        str: Caminho completo para o arquivo de log
"""
def log_init(path: str, start_time: datetime) -> str:
    timestamp   =   start_time.strftime('%Y%m%d_%H%M%S')

    if path.lower().endswith(".txt"):
        #   Se o path termina com .txt, tratado como ficheiro
        base, ext   =   os.path.splitext(path)
        log_path    =   f"{base}_{timestamp}{ext}"
    else:
        #   Se o path não termina com .txt, tratado como diretoria
        os.makedirs(path, exist_ok=True)    #   Verifica se o caminho existe
        log_path    =   os.path.join(path, f"log_{timestamp}.txt")
    
    #   Criar e inicializar o ficheiro de log
    with open(log_path, 'w', encoding='utf-8') as f:
        f.write(SYMBOL_LOG * HEADER_WIDTH_FULL)
        f.write(f"\nLog iniciado em {start_time}\n")
        f.write(SYMBOL_LOG * HEADER_WIDTH_FULL + "\n\n")
    
    return log_path

"""
    Objetivo:
        Captura o output de qualquer função que faça print.
    Args:
        func: Função a ser executada
        *args: Argumentos posicionais para a função
        **kwargs: Argumentos nomeados para a função
    Returns:
        str: Output capturado da função
"""
def capture_print_output(func: Callable, *args, **kwargs) -> str:
    buffer = io.StringIO()
    
    # Captura tanto stdout quanto stderr para funções de erro
    with contextlib.redirect_stdout(buffer):
        # Para capturar stderr também (caso de print_line_error)
        original_stderr =   sys.stderr
        try:
            sys.stderr  =   buffer
            func(*args, **kwargs)
        finally:
            sys.stderr  =   original_stderr
            
    return buffer.getvalue()

""" 
    MAPA DE FUNÇÕES PRINT
"""
TYPE_FUNCTION_MAP: Dict[str, Callable[[Any], None]] = {
    'title'     :   print_title,
    'action'    :   print_action,
    'step'      :   print_step,
    'info'      :   print_line_info,
    'success'   :   print_line_success,
    'warning'   :   print_line_warning,
    'error'     :   print_line_error,
    'header'    :   lambda data: print_line_header(data, SYMBOL_ACTION, WIDTH_MEDIUM),
    'normal'    :   print
}

"""
    Objetivo:
        Remove sequências de escape ANSI de uma string.
    Args:
        text (str): Texto contendo códigos ANSI
    Returns:
        str: Texto limpo sem códigos de formatação
"""
def remove_ansi_codes(text: str) -> str:
    ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
    return ansi_escape.sub('', text)

"""
    Objetivo:
        Escreve os logs e guarda-os no ficheiro, com opção de exibição no terminal.
    Args:
        log_path: Caminho para o arquivo de log.
        data: Dados a serem logados.
        log_type: Tipo de formatação (ex.: 'title','action','step','info',...).
                  Se None => 'normal' (print simples).
        display: Se True, também exibe no terminal. O modo de exibição
                 (reexecutar função formatada vs. print do texto capturado)
                 é controlado pela flag global DISPLAY_USE_RECAPTURE.
    Returns:
        str: Texto capturado que foi escrito no log.
"""
def log_print_info(log_path: str, data: Any, log_type: Optional[str] = None, display: bool = False) -> str:
    #   Armazena o texto formatado capturado
    text    =   None

    #   1.  CAPTURA DO TEXTO FORMATADO
    if log_type and log_type in TYPE_FUNCTION_MAP:
        #   Obtém a função de formatação específica para o tipo
        func    =   TYPE_FUNCTION_MAP[log_type]
        #   Captura a saída formatada em uma string
        text    =   capture_print_output(func, data)
        #   Processa texto para o log
        text    =   remove_ansi_codes(text)
    elif log_type is None:
        #   Caso sem tipo específico - usa print normal
        text    =   capture_print_output(print, data)
    else:
        #   Tipo desconhecido - usa print normal com aviso
        text    =   capture_print_output(print, data)
        text    +=  f"\n[AVISO: Tipo '{log_type}' não reconhecido, usando print normal]\n"

    lines = text.splitlines()

    #   2.  REGISTRO NO ARQUIVO DE LOG
    with open(log_path, 'a', encoding='utf-8') as f:
        for line in lines:
            #   Adiciona cabeçalho decorativo se habilitado
            if ENABLE_LOG_DECORATION:
                timestamp   =   datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                f.write(f"[{timestamp}] [{log_type or 'normal'}] ")
            else:
                f.write(f"[{log_type or 'normal'}] ")

            #   Escreve o conteúdo principal
            f.write(line)
            #   Garante quebra de linha se faltar
            if not line.endswith('\n'):
                f.write('\n')
        #   Adiciona separador decorativo se habilitado
        if ENABLE_LOG_DECORATION:
            f.write(LOG_SEPARATOR + '\n')

    #   3.  EXIBIÇÃO NO TERMINAL
    if display:
        if DISPLAY_USE_RECAPTURE:
            #   Reexecuta a função original para manter formatação/cores
            if log_type and log_type in TYPE_FUNCTION_MAP:
                TYPE_FUNCTION_MAP[log_type](data)
            else:
                print(data)
        else:
            #   Exibe o texto capturado (mais eficiente mas sem cores)
            print(text)
    #   Retorna o texto gerado para uso posterior
    return text

"""
    Objetivo:
        Sempre exibe no terminal E guarda no log.
    Args:
        log_path: Caminho para o arquivo de log
        data: Dados a serem escritos no log e exibidos
        type: Tipo de formatação
    Returns:
        str: Texto capturado
"""
def log_and_print(log_path: str, data: Any, type: Optional[str] = None) -> str:
    return log_print_info(log_path, data, type, display=True)

"""
    Objetivo:
        Apenas guarda no log sem exibir.
    Args:
        log_path: Caminho para o arquivo de log
        data: Dados a serem escritos no log
        type: Tipo de formatação    
    Returns:
        str: Texto capturado
"""
def log_only(log_path: str, data: Any, type: Optional[str] = None) -> str:
    return log_print_info(log_path, data, type, display=False)

"""
    Objetivo:
        Retorna uma lista dos tipos de log disponíveis.
    Returns:
        list: Lista com todos os tipos suportados
"""
def get_available_log_types() -> list:
    return ['title', 'action', 'step', 'info', 'success', 'warning', 
            'error', 'header', 'normal', None]

"""
    Objetivo:
        Finaliza o log com uma mensagem de encerramento.
    Args:
        log_path (str): Caminho para o arquivo de log
        metadata (str): Informação sobre a execução do script
"""
def log_close(log_path: str, metadata: str) -> None:
    with open(log_path, 'a', encoding='utf-8') as f:
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        f.write('\n' + SYMBOL_LOG * HEADER_WIDTH_FULL + '\n')
        f.write(f"Log finalizado em {timestamp}\n")
        f.write(metadata)
        f.write("\n" + SYMBOL_LOG * HEADER_WIDTH_FULL + "\n")

# ------------------------------------   PACOTES   ------------------------------------ #
"""
    Objetivo:
        Escreve a lista de todos os pacotes Python instalados no ambiente atual 
        para um arquivo de texto especificado. O arquivo será criado ou sobrescrito
        com uma lista formatada contendo nome e versão de cada pacote.
    Args:
        file_path (str): Caminho completo para o arquivo .txt onde os pacotes serão escritos.
                        Se o arquivo já existir, seu conteúdo será completamente substituído.
"""
def print_packages_list_in_file(file_path: str) -> None:
    # Garantir que o diretoria existe
    output_dir  =   Path(file_path).parent
    os.makedirs(output_dir, exist_ok=True)

    with open(file_path, 'w', encoding='utf-8') as file:
        file.write("=== Pacotes Instalados ===\n")
        for package in sorted(pkg_resources.working_set, key=lambda x: x.project_name.lower()):
            file.write(f"{package.project_name}=={package.version}\n")
        file.write("=== FIM ===")

"""
    Objetivo:
        Exibe no terminal a lista de todos os pacotes Python instalados no ambiente atual,
        apresentando cada pacote com seu nome e versão de forma organizada e ordenada
        alfabeticamente por nome do projeto.
"""
def print_packages_list_in_terminal() -> None:
    print("=== Pacotes Instalados ===")
    for package in sorted(pkg_resources.working_set, key=lambda x: x.project_name.lower()):
        print(f"{package.project_name}=={package.version}")
    print("=== FIM ===")

# -----------------------------------  ARCHITECTURE  ---------------------------------- #
"""
    Objetivo:
        Exibe a estrutura de diretorias e arquivos do projeto no terminal ou salva em um arquivo.
    Args:
        print_in_file (bool, optional): 
            Se True, salva a arquitetura no arquivo 'project_structure.txt' no diretoria raiz.
            Se False (padrão), imprime a estrutura no terminal.
"""
def print_project_structure(print_in_file: bool = False) -> None:
    root_dir    =   get_project_root_dir()
    lines       =   [f"{os.path.basename(root_dir)}/"]
    _print_tree(root_dir, prefix="", lines=lines)

    if print_in_file:
        output_path =   os.path.join(root_dir, "project_structure.txt")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    else:
        for line in lines:
            print(line)
    
"""
    Objetivo:
        Construir a representação em árvore da estrutura de diretorias.
    Args:
        current_path (str): Caminho absoluto da diretoria atual sendo processado.
        prefix (str): Prefixo de indentação para o nível atual da árvore.
        lines (list): Lista acumuladora para armazenar as linhas da representação da árvore.
"""
def _print_tree(current_path: str, prefix: str, lines: list) -> None:
    try:
        entries = sorted(os.listdir(current_path))
        # Filtrar arquivos/diretorias ocultos
        entries = [e for e in entries if not e.startswith(".")] #   Ignorar ocultos
        full_paths = [os.path.join(current_path, e) for e in entries]
    except PermissionError:
        lines.append(f"{prefix}└── [acesso negado]")
        return

    #   Caso especial: diretoria contendo apenas  arquivos .json
    if entries and all(os.path.isfile(p) and p.endswith(".json") for p in full_paths) and entries:
        max_files   =   5
        limited     =   entries[:max_files]
        for entry in limited:
            lines.append(f"{prefix}├── {entry}")
        if len(entries) > max_files:
            # lines.append(f"{prefix}└── ...")
            lines.append(f"{prefix}└── ... ({len(entries) - max_files} arquivos omitidos)")
        else:
            lines.append(f"{prefix}└── {entries[-1]}")
        return

    #   Processamento normal de diretorias/arquivos
    last_index  =   len(entries) - 1

    for i, entry in enumerate(entries):
        full_path   =   os.path.join(current_path, entry)
        is_last     =   i == last_index
        
        connector       =   "└── " if is_last else "├── "
        display_name    =   f"{entry}/" if os.path.isdir(full_path) else entry
        lines.append(f"{prefix}{connector}{display_name}")

        #   Processar recursivamente subdiretorias
        if os.path.isdir(full_path):
            extension   =   "    " if is_last else "│   "
            _print_tree(full_path, prefix + extension, lines)

# --------------------------------------  TESTE  -------------------------------------- #
"""
    Objetivo:
        Função para testar cores e formatações.
"""
def test_colors() -> None:
    """
    Função para testar todas as cores e formatações
    """
    print_title("TESTE DE CORES")
    print_action("Esta é uma ação")
    print_step("Este é um passo")
    print_line_error("Esta é uma mensagem de erro")
    print_line_success("Esta é uma mensagem de sucesso")
    print_line_warning("Esta é uma mensagem de aviso")
    print_line_info("Esta é uma mensagem informativa")
    print("Esta é uma mensagem normal")

"""
    Objetivo:
        Função para testar logs.
"""
def test_log() -> None:
    logfile     =   "meu_log.txt"
    log_print_info(logfile, "Iniciando processo", "title", display=True)
    log_print_info(logfile, "Executando ação X", "action", display=True)
    log_print_info(logfile, "Passo 1 concluído", "step", display=True)
    log_print_info(logfile, "Mensagem simples", None, display=True)
    log_print_info(logfile, "Mensagem sem tipo", display=True)
    log_print_info(logfile, "Tipo inválido exemplo", "unknown_type", display=True)


# ************************************************************************************* #
# ***********************************   RUN         *********************************** #
# ************************************************************************************* #

if __name__ == "__main__":
    test_colors()
    test_log()
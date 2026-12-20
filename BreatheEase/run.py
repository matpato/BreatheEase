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
import signal       #   Permite lidar com sinais do sistema e interrupções
import subprocess   #   Permite executar comandos do sistema/subprocessos diretamente a partir do código Python

#   Manipulação de tempo e datas
import time                     #   Fornece funções relacionadas com tempo, medição de desempenho e pausas
from datetime import datetime   #   Fornece classes para manipulação avançada de datas e horas

import traceback

import shlex

#   Tipagem estática e padrões avançados
from typing import Any, Optional, List, Dict, Union  #   Tipos para anotações estáticas e documentação

# ------------------------------------  DIRETORIAS  ----------------------------------- #
from utils.u0_system.utils_0_0_system import get_project_root_dir

# ------------------------------------  IMPRESSÃO  ------------------------------------ #
from utils.u0_system.utils_0_1_prints import ( print_title, print_action, print_step,
                                    print_line_success, print_line_info, print_line_error,
                                    print_project_structure
)

# ----------------------------------  CONFIGURAÇÕES  ---------------------------------- #
from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase, PhaseConfig

# ************************************************************************************* #
# ***********************************   FUNCTIONS   *********************************** #
# ************************************************************************************* #
# ------------------------------------  DIRETORIAS  ----------------------------------- #
"""
    Objetivo:
        Cria todas as diretorias principais para guardar os dados do projeto.
    Args:
        config_app (MyConfiguration): Objeto de configuração da fase APP.
"""
def prepare_directories(config: MyConfiguration) -> None:
    print_step("Preparar Diretorias")
    directories =   [
        config.dir_data,
        config.dir_results,
        config.dir_blacklist,
        config.dir_lexicon,
        config.dir_semantic_bases,
        # config.dir_garbage,
        config.dir_info_app
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print_line_success(f"Diretoria {directory} verificada/criada.")

# --------------------------------------  DOCKER  ------------------------------------- #
"""
    Objetivo:
        Manipula sinais de interrupção (Ctrl+C) para encerramento controlado do programa.
    Args:
        sig (int): Número do sinal recebido.
        frame (Any): Frame de execução atual.
"""
def signal_handler(sig: int, frame: Any) -> None:
    print("\n\nInterrupção recebida. Encerrando...")
    sys.exit(0)

"""
    Objetivo:
        Limpa o ambiente Docker removendo contêineres, imagens e redes associados ao projeto.
    Args:
        config (MyConfiguration): Objeto de configuração contendo nomes dos recursos Docker.
"""
def clean_docker_environment(config: MyConfiguration) -> None:
    print_action("Limpando ambiente Docker")

    #   Parar e remover contêineres
    subprocess.run(["docker", "stop", config.mysql_container], stderr=subprocess.DEVNULL)
    subprocess.run(["docker", "rm", config.mysql_container], stderr=subprocess.DEVNULL)
    
    # Remover imagens
    subprocess.run(["docker", "rmi", config.pre_kb_image], stderr=subprocess.DEVNULL)
    subprocess.run(["docker", "rmi", config.pos_kb_image], stderr=subprocess.DEVNULL)
    
    # Remover rede
    subprocess.run(["docker", "network", "rm", config.mysql_network], stderr=subprocess.DEVNULL)
    
    # Limpar dados não utilizados
    subprocess.run(["docker", "system", "prune", "-f"])
    
    print_line_success("Ambiente Docker limpo com sucesso.")

"""
Limpeza seletiva de contêineres e imagens via menu numérico.
"""
def clean_docker_selective():
    print_action("Limpeza Seletiva de Contêineres e Imagens")

    #   Listar contêineres
    containers  =   subprocess.run(
        ["docker", "ps", "-a", "--format", "{{.Names}}"],
        capture_output=True, text=True
    ).stdout.strip().splitlines()

    if containers:
        print("\nContêineres disponíveis:")
        for i, c in enumerate(containers, 1):
            print(f"{i}. {c}")
        choice  =   input("Digite os números dos contêineres para apagar (ex: 1 3 4), ENTER para ignorar: ")
        if choice.strip():
            for idx in choice.split():
                try:
                    name    =   containers[int(idx) - 1]
                    subprocess.run(["docker", "stop", name], stderr=subprocess.DEVNULL)
                    subprocess.run(["docker", "rm", name], stderr=subprocess.DEVNULL)
                    print_line_success(f"Contêiner {name} removido.")
                
                except (IndexError, ValueError):
                    print_line_error(f"Opção inválida: {idx}")
    
    else:
        print("Nenhum contêiner encontrado.")

    #   Listar imagens
    images  =   subprocess.run(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}"],
        capture_output=True, text=True
    ).stdout.strip().splitlines()

    if images:
        print("\nImagens disponíveis:")
        for i, img in enumerate(images, 1):
            print(f"{i}. {img}")
        choice  =   input("Digite os números das imagens para apagar (ex: 2 5), ENTER para ignorar: ")
        if choice.strip():
            for idx in choice.split():
                try:
                    img =   images[int(idx) - 1]
                    subprocess.run(["docker", "rmi", img], stderr=subprocess.DEVNULL)
                    print_line_success(f"Imagem {img} removida.")
                
                except (IndexError, ValueError):
                    print_line_error(f"Opção inválida: {idx}")
    
    else:
        print("Nenhuma imagem encontrada.")

"""
Verifica se uma imagem Docker existe localmente.
"""
def docker_image_exists(image_name: str) -> bool:
    result = subprocess.run(
        ["docker", "image", "inspect", image_name],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    return result.returncode == 0

"""
    Objetivo:
        Inicia o contêiner MySQL com as configurações especificadas.
    Args:
        config (MyConfiguration): Objeto de configuração com parâmetros do MySQL.
    Returns:
        bool: True se o contêiner foi iniciado com sucesso, False caso contrário.
"""
def start_mysql_container(config: MyConfiguration) -> bool:
    print_step("Iniciando contêiner MySQL")
    
    #   Verificar se a rede existe
    network_check   =   subprocess.run(
        ["docker", "network", "inspect", config.mysql_network],
        capture_output=True
    )
    if network_check.returncode !=  0:
        subprocess.run(
            ["docker", "network", "create", config.mysql_network],
            check=True
        )
    
    #   Verificar se o contêiner já está em execução
    container_check =   subprocess.run(
        ["docker", "ps", "-q", "-f", f"name={config.mysql_container}"],
        capture_output=True,
        text=True
    )
    if container_check.stdout.strip():
        print_line_info(f"Contêiner MySQL {config.mysql_container} já está em execução.")
        return True
    
    try:
        #   Inicializar MySQL
        subprocess.run([
            "docker", "run", "-d",
            "--name", config.mysql_container,
            "--network", config.mysql_network,
            "-p", "3306:3306",
            "-e", "MYSQL_ROOT_PASSWORD=1234",
            "-e", "MYSQL_DATABASE=entities_similarities",
            "-v", f"{config.dir_data}:/app/data",
            "--memory=1g",
            "--cpus=1",
            config.mysql_image,
            "--default-authentication-plugin=mysql_native_password"
        ], check=True)

        #   Esperar o MySQL inicializar
        print("Aguardando inicialização do MySQL...")
        time.sleep(30)
        return True
    except subprocess.CalledProcessError as e:
        print_line_error(f"Falha ao iniciar MySQL: {e}")
        return False

"""
    Objetivo:
        Constrói uma imagem Docker a partir de um Dockerfile.
    Args:
        image_name (str): Nome da imagem a ser construída.
        dockerfile_dir (str): Diretoria contendo o Dockerfile.
    Returns:
        bool: True se a imagem foi construída com sucesso, False caso contrário.
"""
def build_docker_image(image_name: str, dockerfile_dir: str) -> bool:
    print_step(f"Construindo imagem {image_name}")

    #   Verificar se a imagem já existe
    if docker_image_exists(image_name):
        print_line_info("Imagem base já existe. Pulando construção.")
        return True

    try:
        #   Obter raiz do projeto
        project_root    =   get_project_root_dir()

        #   Obter caminho completo do Dockerfile
        dockerfile_path =   os.path.join(dockerfile_dir, "Dockerfile")

        # Verificar se o Dockerfile existe
        if not os.path.exists(dockerfile_path):
            print_line_error(f"Dockerfile não encontrado em: {dockerfile_path}")
            return False

        print(f"Construindo imagem de: {dockerfile_path}")
        print(f"Contexto: {project_root}")
        
        #   Listar ficheiros na diretória de construção
        print("Ficheiros na diretória Docker:")
        for f in os.listdir(dockerfile_dir):
            print(f" - {f}")

        #   Desativar BuildKit para ver a saída completa
        # env                             =   os.environ.copy()
        # env["DOCKER_BUILDKIT"]          =   "0"
        # env["COMPOSE_DOCKER_CLI_BUILD"] =   "0"

        #   Executar construção
        result  =   subprocess.run(
            [
                "docker", "build",
                # "--progress=plain",
                # "--no-cache",
                "-t", image_name, 
                "-f", dockerfile_path,
                # "--quiet",
                project_root
            ],
            check=True,
            #   Mostrar saída do Docker
            stdout=sys.stdout, 
            # stdout=subprocess.PIPE,
            #   Mostrar erros do Docker
            stderr=sys.stderr, 
            # stderr=subprocess.PIPE,
            text=True,
            encoding='utf-8',
            errors='replace'
            # env=env
        )

        # Exibir apenas informações essenciais
        if result.stdout:
            print(f"✓ {result.stdout.strip()}")
        if result.stderr:
            print_line_info(f"Logs do Docker: {result.stderr[:200]}...")  # Limitar tamanho

        print_line_success("Imagem construída com sucesso")
        return True
    except subprocess.CalledProcessError as e:
        print_line_error(f"Erro na construção da imagem base {image_name}: {e}")
        return False

"""
    Objetivo:
        Executa um comando dentro de um contêiner Docker com configurações específicas.
    Args:
        image_name (str): Nome da imagem Docker a ser executada.
        command (List[str]): Comando e argumentos a serem executados.
        phase_type (int): Tipo de fase (1 = pós-KB, outros = pré-KB).
        config (MyConfiguration): Objeto de configuração para mapeamento de volumes.
        phase (PhaseConfig): Configuração da fase atual.
        script_idx (int): Índice do script na lista de scripts da fase (para nome do container).
        network (Optional[str]): Nome da rede Docker a ser utilizada.
    Returns:
        bool: True se o comando foi executado com sucesso, False caso contrário.
"""
def run_container_command(image_name: str, command: List[str], phase_type: int, config: MyConfiguration, phase: PhaseConfig, network: Optional[str] = None) -> bool:
    print_step(f"Construindo comando para {phase.name}")

    #   1. Gerar nome único para o container
    container_name  =   f"tfm6_{phase.id}_{phase.name.lower().replace(' ', '_')}"
    
    #   Obter lista de requerimentos (apenas nomes de arquivo)
    # req_files   =   [os.path.basename(req) for req in phase.requirements]
    # req_arg     =   ",".join(req_files)

    #   2. Verificar se o container já existe
    container_check =   subprocess.run(
        ["docker", "ps", "-a", "-q", "-f", f"name={container_name}"],
        capture_output=True, 
        text=True
    )
    container_exists    =   bool(container_check.stdout.strip())

    #   3. Criar container se não existir
    if not container_exists:
        #   Expandir variáveis de ambiente
        current_dir     =   os.getcwd()
        project_root    =   get_project_root_dir()

        #   Configurar volumes
        volumes =   [
            # f"{current_dir}:/app",
            f"{os.path.join(current_dir, 'data')}:/app/data",
            f"{os.path.join(current_dir, 'config')}:/app/config"
        ]
        
        if phase_type == 0: #   Pré-KB
            volumes.insert(0, f"{current_dir}:/app")
        
        elif phase_type == 2: #   CONTENTBASED
            volumes.insert(0, f"{current_dir}:/app")
        
        elif phase_type == 3: #   COLLABORATIVE
            volumes.insert(0, f"{current_dir}:/app")
    
        #   Construir comando Docker
        docker_cmd = [
            # "docker", "run", "--rm", "-it",
            "docker", "run", "-dit",
            "--name", container_name,
            *[item for vol in volumes for item in ["-v", vol]],
            #   Adicionar permissão para Windows:
            "-e", "PYTHONFAULTHANDLER=1",
            "-e", "PYTHONUNBUFFERED=1",
            # Definir diretoria de trabalho
            "-w", "/app"  
        ]

        #   flags extras apenas para phase_type == 1 Pos-KB
        if phase_type == 1:
            docker_cmd.extend([
                "-e", "PYTHONPATH=/app:/usr/local/lib/python3.9/site-packages",
                "-e", "PYTHONIOENCODING=utf-8"
            ])
        #   flags extras apenas para phase_type == 2 CONTENTBASED
        if phase_type == 2:
            docker_cmd.extend([
                "-e", "PYTHONIOENCODING=utf-8",
                "-e", "LANG=C.UTF-8",
            ])
            #   Adicionar modo interativo para a fase CONTENTBASED
            # docker_cmd.extend(["-i", "--tty"])
            docker_cmd.extend(["-it"])
    
        #   Adicionar rede se especificado
        if network:
            docker_cmd.extend(["--network", network])

        #   Configurações de recursos baseadas no tipo de fase
        if phase_type == 1:  # pós-KB
            docker_cmd.extend([
                "--memory=16g",
                "--cpus=8",
                "--oom-kill-disable",
                "--dns", "8.8.8.8",   # ← ADICIONAR AQUI
                "--dns", "8.8.4.4"    # ← ADICIONAR AQUI
            ])
        elif phase_type == 2:  # contentbased
            docker_cmd.extend([
                "--memory=4g",
                "--cpus=2"
            ])
        elif phase_type == 3:  # collaborative
            docker_cmd.extend([
            "--memory=16g",
            "--cpus=4",
            "--oom-kill-disable"
        ])
        else:
            docker_cmd.extend([
                "--memory=2g",
                "--cpus=1.5"
            ])

        docker_cmd.append(image_name)

        try:
            subprocess.run(docker_cmd, check=True)
            print_line_success(f"Container {container_name} criado e iniciado.")

            # Para fases pós-KB (tipo 1), conectar também à rede bridge padrão
            # para que o container tenha acesso à Internet (necessário para serviços como ChEBI)
            if phase_type == 1:
                subprocess.run(
                    ["docker", "network", "connect", "bridge", container_name],
                    check=True
                )
                print_line_info(f"Container {container_name} conectado à rede bridge para acesso externo.")

            # Esperar o container iniciar completamente
            time.sleep(3)
        except subprocess.CalledProcessError as e:
            print_line_error(f"Erro ao criar container {container_name}: {e}")
            return False
    
    #   4. Converter comando para lista se for string
    if isinstance(command, str):
        command_parts = shlex.split(command)
    else:
        command_parts = command

    #   5. Executar comando no container 
    if phase_type == 2 or phase_type == 3: #   CONTENTBASED, COLLABORATIVE
        #   usar exec com -it para modo interativo
        exec_cmd    =   ["docker", "exec", "-it", container_name] + command_parts
    else:
        exec_cmd    =   ["docker", "exec", container_name] + command_parts
    
    try:
        print(f"Executando comando: {' '.join(exec_cmd)}")
        # result = subprocess.run(
        #     exec_cmd,
        #     check=True,
        #     # Saída padrão direta
        #     stdout=sys.stdout, 
        #     # Erros diretos
        #     stderr=sys.stderr,
        #     text=True,
        #     # Forçar codificação UTF-8
        #     encoding='utf-8',
        #     # Substituir caracteres inválidos
        #     errors='replace'   
        # )

        # Configurar parâmetros de subprocess baseados no tipo de fase
        subprocess_kwargs = {
            'check': True,
            'text': True,
            'encoding': 'utf-8',
            'errors': 'replace'
        }
        # Para fases não interativas, redirecionar stdout e stderr
        if phase_type != 2:
            #   Saída padrão direta
            subprocess_kwargs['stdout'] =   sys.stdout
            #   Erros diretos
            subprocess_kwargs['stderr'] =   sys.stderr

        result = subprocess.run(exec_cmd, **subprocess_kwargs)

        return True

    except subprocess.CalledProcessError as e:
        print_line_error(f"Erro na execução do comando: {e}")

        # print_line_error(f"Detalhes: {e.stderr}")
        if phase_type != 2:
            print_line_error(f"Detalhes: {e.stderr}")

        # Obter logs do container para diagnóstico
        logs = subprocess.run(
            ["docker", "logs", container_name],
            capture_output=True,
            text=True
        )
        print_line_error("Logs do container:")
        print(logs.stdout)
        print(logs.stderr)

        return False

# ---------------------------------------  MENU   ------------------------------------- #
"""
    Objetivo:
        Exibe o menu interativo e captura a escolha do usuário.
    Args:
        cfg (MyConfiguration): Objeto de configuração com definições de fases.
    Returns:
        str: Opção selecionada pelo usuário.
"""
def show_menu(cfg: MyConfiguration) -> str:
    print_title("TFM6 - Breatheease Scholar")

    for phase_id in sorted(cfg.phases.keys()):
        phase = cfg.phases[phase_id]
        # print(f"{phase_id}. Fase {phase.name} - {phase.description}")

        #   Garantir que as strings são decodificadas corretamente
        try:
            description =   phase.description.encode('latin-1').decode('utf-8')
        except (UnicodeEncodeError, UnicodeDecodeError):
            description =   phase.description
        print(f"{phase_id}. Fase {phase.name} - {description}")

    print(f"{len(cfg.phases)}. Executar Todas as Fases")
    print(f"{len(cfg.phases)+1}. Imprimir Arquitetura do projeto")
    print(f"{len(cfg.phases)+2}. Limpar Ambiente Docker")
    print(f"{len(cfg.phases)+3}. Sair")

    return input("Escolha uma opção: ")   

# -------------------------------------  CHOICES  ------------------------------------- #
"""
    Objetivo:
        Executa sequencialmente todas as fases do fluxo de processamento.
    Args:
        config (MyConfiguration): Objeto de configuração com definições das fases.
    Returns:
        bool: True se todas as fases foram executadas com sucesso, False caso contrário.
"""
def run_all_phases(config: MyConfiguration) -> bool:
    for phase_id in sorted(config.phases.keys()):
        phase   =   config.phases[phase_id]
        print_action(f"Iniciando Fase {phase_id} - {phase.name}")
        if not run_phase(phase_id, config):
            print_line_error(f"Falha na fase {phase_id}. Abortando.")
            return False
    
    return True

"""
    Objetivo:
        Executa uma fase específica do fluxo de processamento.
    Args:
        phase_id (str): Identificador da fase a ser executada.
        config (MyConfiguration): Objeto de configuração com parâmetros da fase.
    Returns:
        bool: True se a fase foi executada com sucesso, False caso contrário
"""
def run_phase(phase_id: str, config: MyConfiguration) -> bool:
    #   Verificar fase
    phase   =   config.phases.get(phase_id)
    #   Fase não encontrada
    if not phase:
        print_line_error(f"Fase {phase_id} não encontrada!")
        return False
    
    #   Determinar tipo de fase e configurações correspondentes
    if phase.is_pre_kb():       #   Pré-KB
        docker_dir  =   config.dir_docker_pre_kb
        image_name  =   config.docker_image_pre_kb
        network     =   None
    elif phase.is_post_kb():    #   Pós-KB
        #   Verificar MYSQL
        if not start_mysql_container(config):
            return False
        docker_dir  =   config.dir_docker_pos_kb
        image_name  =   config.docker_image_pos_kb
        network     =   config.mysql_network
    elif phase.is_contentbased():   #   CONTENT-BASED
        docker_dir  =   config.dir_docker_contentbased
        image_name  =   config.docker_image_contentbased
        network     =   None
    elif phase.is_collaborative():   #   COLLABORATIVE
        docker_dir  =   config.dir_docker_collaborative
        image_name  =   config.docker_image_collaborative
        network     =   None
    else:
        print_line_error("Impossivel identificar o tipo de imagem")
        return False
    
    #   Construir imagem Docker
    if not build_docker_image(
        image_name,
        docker_dir
    ):
        return False
    
    #   Executar scripts
    project_root        =   get_project_root_dir()
    for script in phase.scripts:
        rel_path        =   os.path.relpath(script, project_root)
        # Corrigir barras para o container (Linux)
        rel_path        =   rel_path.replace('\\', '/')
        # Construir caminho absoluto no container
        container_path  =   f"/app/{rel_path}"

        print(f"Preparando para executar: {container_path}")

        if not run_container_command(
            image_name,
            # ["python", script],
            ["python", container_path],
            phase_type=phase.image_type,
            config=config,
            phase=phase,
            network=network
        ):
            return False

    return True


# ************************************************************************************* #
# *************************************   MAIN    ************************************* #
# ************************************************************************************* #
def main():
    try:
        start   =   datetime.now()
        print_action("Preparando Ambiente")

        #   Obter configurações
        cfg =   MyConfiguration.get_instance(ProjectPhase.APP)
        
        #   Garantir estrutura de diretorias principais
        prepare_directories(cfg)

        #   Obter caminho para o ficheiro log
        # path_log    =   cfg.set_path_log_and_init(cfg.path_log_app, start)
        
        #   Imprimindo Arquitetura do Projeto num ficheiro
        print_project_structure(True)

        while True:
            choice = show_menu(cfg)

            total_phases    =   len(cfg.phases)
            phase_structure =   total_phases+1
            phase_clean     =   total_phases+2
            phase_exit      =   total_phases+3

            if choice.isdigit() and int(choice) < total_phases:
                phase_id = choice
                phase = cfg.phases[phase_id]
                print_action(f"Iniciando Fase {phase_id} - {phase.name}")
                run_phase(phase_id, cfg)
                # break
            
            elif choice == str(total_phases):
                print_action("Executando Todas as Fases")
                run_all_phases(cfg)

            elif choice == str(phase_structure):
                print_project_structure(False)
                
            elif choice == str(phase_clean):
                print(f"Escolhida opção {choice}. Limpar Ambiente Docker")
                clean_docker_selective()
                # clean_docker_environment(cfg)
                
            
            elif choice == str(phase_exit):
                print("Encerrando...")
                break
            
            else:
                print_line_error("Opção inválida. Tente novamente.")
        
    except subprocess.CalledProcessError as e:
        print_line_error(f"Erro inesperado: {str(e)}")
        traceback.print_exc()
        sys.exit(1)


# ************************************************************************************* #
# ***********************************   RUN         *********************************** #
# ************************************************************************************* #
if __name__ == "__main__":
    #   Registrar manipulador de sinal para Ctrl+C
    # signal.signal(signal.SIGINT, signal_handler)
    
    #   Correr função MAIN
    main()
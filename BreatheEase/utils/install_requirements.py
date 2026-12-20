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

import subprocess
import sys
import os

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase

"""
    Instala os requerimentos para uma fase específica do projeto
    
    Args:
        phase_id (str): ID da fase (ex: '0', '1', '2')
    
    Returns:
        bool: True se a instalação foi bem sucedida, False caso contrário
"""
def install_phase_requirements(phase_id: str) -> bool:
    try:
        # Obter configuração
        config = MyConfiguration.get_instance(ProjectPhase.APP)
        phase = config.phases.get(phase_id)

        if not phase:
            print(f"✖ Fase {phase_id} não encontrada!", file=sys.stderr)
            return False
        
        print(f"=== Instalando requerimentos para fase {phase_id} ===")

        # Instalar cada arquivo de requerimentos
        for req_file in phase.requirements:
            if not os.path.exists(req_file):
                print(f"✖ Arquivo não encontrado: {req_file}", file=sys.stderr)
                continue

            print(f"• Instalando: {os.path.basename(req_file)}")

            try:
                result = subprocess.run(
                    [
                        # "sudo", "-u", "appuser",
                        sys.executable, "-m", "pip", "install",
                        #  "--user",
                        #  "--no-cache-dir",
                        "-r", req_file
                    ],
                    check=True,
                    stdout=sys.stdout,
                    stderr=sys.stderr
                )
                if result.returncode != 0:
                    return False
                
            except subprocess.CalledProcessError as e:
                print(f"✖ Erro na instalação: {e}", file=sys.stderr)
                return False

            print("✓ Requerimentos instalados com sucesso!")
            return True

    except Exception as e:
        print(f"✖ Erro inesperado: {str(e)}", file=sys.stderr)
        return False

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

from utils.u0_system.utils_0_1_prints import test_colors, test_log, print_packages_list_in_file, print_packages_list_in_terminal

from utils.u0_system.utils_0_3_myconfiguration import MyConfiguration, ProjectPhase


import os
from pathlib import Path






if __name__ == "__main__":
    print("Testando")
    cfg =   MyConfiguration.get_instance(ProjectPhase.TEST)

    print_packages_list_in_file(cfg.path_test_package)
    print_packages_list_in_terminal()
    test_colors()
    #test_log()

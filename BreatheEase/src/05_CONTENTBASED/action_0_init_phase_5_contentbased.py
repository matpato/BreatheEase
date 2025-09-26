import sys
from utils.install_requirements import install_phase_requirements


if __name__ == "__main__":
    success = install_phase_requirements("5")
    sys.exit(0 if success else 1)
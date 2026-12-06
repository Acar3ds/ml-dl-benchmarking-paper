# 1. Limpiar y clonar tu NUEVO repositorio
!rm -rf TU-NUEVO-REPO
!git clone https://github.com/TU-USUARIO/TU-NUEVO-REPO.git

# 2. Agregar src al path y moverse al directorio
import sys
sys.path.insert(0, "TU-NUEVO-REPO/src")
%cd TU-NUEVO-REPO

# 3. Ejecutar el benchmark completo (ML + DL)
%run benchmark.py
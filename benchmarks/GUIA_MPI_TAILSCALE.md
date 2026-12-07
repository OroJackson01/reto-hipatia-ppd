# Guía corta: 3_MPI_Cpp entre dos PCs por Tailscale

IPs: PC-A `100.116.96.21`, PC-B `100.115.113.64`. Repo en `C:\Reto` en **ambos** (misma ruta).

## Por qué fallaba (MS-MPI)
1. `ctypes.CDLL` (Python ≥ 3.8) ignora `PATH` para dependencias → `libgomp-1.dll`, `libstdc++-6.dll`… no se encontraban.
2. Los procesos remotos los lanza `smpd.exe` sin el `PATH` interactivo → ni `g++` ni MinGW visibles.
3. Si un rank falla al cargar la DLL, los demás mueren con `init called when another process has exited without calling init`.
4. `--hosts "a:1,b:1"` con `--mpi-ranks 1 2`: ahora ranks=1 usa solo el primer host; ranks > slots se descartan.

Arreglos aplicados: registro de `add_dll_directory` (handles vivos + PATH) en `run_benchmarks.py` y en `practice/student/*_model.py`; `make` copia las DLLs de runtime junto a `libhipatia_native.dll`; el error de carga ahora muestra rank, host, python, DLL y excepción real.

## Opción A (recomendada si ya funcionó anoche): MS-MPI + carpeta autocontenida
Ambos PCs, una sola vez (PowerShell **admin**):
```powershell
# 1. Compilar y copiar runtime (mismo x64 toolchain)
cd C:\Reto\practice\student\3_MPI_Cpp
$env:Path = "C:\mingw64\bin;$env:Path"; mingw32-make clean; mingw32-make
#    -> deben aparecer libgomp-1/libstdc++-6/libwinpthread-1/libgcc_s_seh-1.dll junto a libhipatia_native.dll
# 2. Firewall: smpd y aplicaciones MPI por la interfaz Tailscale
New-NetFirewallRule -DisplayName "MSMPI smpd" -Program "C:\Program Files\Microsoft MPI\Bin\smpd.exe" -Direction Inbound -Action Allow -Profile Any
New-NetFirewallRule -DisplayName "Python MPI" -Program "C:\Users\niloc\AppData\Local\Programs\Python\Python312\python.exe" -Direction Inbound -Action Allow -Profile Any
# 3. Mismo usuario local con la misma contraseña en los dos PCs, y smpd en marcha
smpd -d 0   # o: Start-Service msmpi   (servicio "MS-MPI Launch Service")
```
Credenciales guardadas (una vez, en PC-A, con el usuario común):
```powershell
mpiexec -savecreds
```
Lanzamiento (desde PC-A, `C:\Reto`):
```powershell
python benchmarks\scripts\run_benchmarks_mpi.py --sizes large xlarge --sky-models isotropic anisotropic `
  --reps 1 --mpi-ranks 1 2 --omp-threads 6 `
  --hosts "100.116.96.21:1,100.115.113.64:1" `
  --mpi-extra-args "-wdir C:\Reto" `
  --remote-python "C:\Users\niloc\AppData\Local\Programs\Python\Python312\python.exe" `
  --remote-repo-root C:\Reto
# Python distinto en cada PC:
#   --remote-python "100.116.96.21=C:\Python314\python.exe,100.115.113.64=C:\Users\niloc\AppData\Local\Programs\Python\Python312\python.exe"
```
Diagnóstico rápido de DLL en el nodo remoto (debe imprimir `OK`):
```powershell
mpiexec -hosts 1 100.115.113.64 1 -wdir C:\Reto C:\Users\niloc\AppData\Local\Programs\Python\Python312\python.exe -c "import os;os.environ['HIPATIA_IMPL']='3_MPI_Cpp';import practice.student.thermal_model as t;print('OK' if t._lib else t._LIB_ERROR)"
```

## Opción B (menos problemática a largo plazo): WSL2 Ubuntu + OpenMPI
Sin servicio smpd, sin credenciales de Windows, sin DLLs: SSH + `.so`. Pega: WSL2 tiene red NAT propia, así que lo más simple es instalar **Tailscale dentro de WSL** (cada WSL obtiene su propia IP 100.x).

En ambos (dentro de Ubuntu/WSL2):
```bash
sudo apt update && sudo apt install -y build-essential openmpi-bin libopenmpi-dev python3-venv openssh-server
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up            # anota IP: tailscale ip -4
sudo service ssh start
git clone <repo> ~/Reto && cd ~/Reto && python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
make -C practice/student/3_MPI_Cpp        # genera libhipatia_native.so
ssh-keygen -t ed25519 -N "" && ssh-copy-id <usuario>@<IP_WSL_del_otro>   # login sin contraseña en ambos sentidos
```
Lanzamiento (desde el WSL de PC-A, repo en la **misma ruta** en ambos):
```bash
cd ~/Reto && . .venv/bin/activate
python benchmarks/scripts/run_benchmarks_mpi.py --sizes large xlarge --sky-models isotropic anisotropic \
  --reps 1 --mpi-ranks 1 2 --omp-threads 6 \
  --hosts "<IP_WSL_A>:1,<IP_WSL_B>:1" \
  --mpi-extra-args "--mca btl_tcp_if_include tailscale0 --mca oob_tcp_if_include tailscale0 -x PATH -x VIRTUAL_ENV --wdir /home/<usuario>/Reto" \
  --remote-python "/home/<usuario>/Reto/.venv/bin/python" --remote-repo-root "/home/<usuario>/Reto"
```
(Si el usuario difiere entre PCs, `--remote-python` por IP: `ipA=/home/a/Reto/.venv/bin/python,ipB=/home/b/...`; mejor usar el mismo nombre de usuario.)

## Comparativa
| | A: MS-MPI | B: WSL2 + OpenMPI |
|---|---|---|
| Setup | smpd, firewall, usuario común, `-savecreds`, DLLs | apt + ssh + Tailscale en WSL |
| Fallos típicos | DLLs, PATH de smpd, credenciales, firewall | ssh keys, `tailscale0` en WSL |
| Rendimiento | nativo Windows | similar (algo de overhead WSL2) |
| Recomendación | si ya está montado | mejor para repetir sin pelear |

Nota: la latencia VPN (~80 ms RTT efectivo en barreras) penaliza cualquier opción; mantener `thermal` en local con OpenMP (ya refactorizado) y comunicar solo en radiación/vista. `*.dll` está en `.gitignore`: compila con `make` en cada PC o copia la carpeta `3_MPI_Cpp` completa (con las DLLs de runtime).

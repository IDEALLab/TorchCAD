"""Run the TorchCAD GUI on an Euler GPU node and show it here through VNC.

Works on Windows, Linux and macOS. Needs Python 3.9+, the OpenSSH client with
key login to Euler, and the TigerVNC or TurboVNC Viewer. Setup and usage:
docs/content/gui.md, section "Running on Euler".

    python scripts/euler_gui/euler_gui.py --gpu 6000
    python scripts/euler_gui/euler_gui.py --gpu 4090 --src /cluster/scratch/$USER/my-checkout
    python scripts/euler_gui/euler_gui.py install
"""

# Lets Python 3.9 (macOS system python) read `str | None`.
from __future__ import annotations

import argparse
import glob
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent
GPUS = {"6000": "rtx_pro_6000:1", "4090": "rtx_4090:1"}
BASE = "$SCRATCH/torchcad-euler-gui"  # tools and job files on Euler

# JPEG presets: (minimum link speed in Mbit/s, TurboVNC flags, TigerVNC flags).
QUALITY = {
    "high": (  # perceptually lossless
        100,
        ["-Quality", "95", "-Subsampling", "1X"],
        ["-AutoSelect=0", "-QualityLevel", "9", "-FullColor"],
    ),
    "medium": (
        20,
        ["-Quality", "80", "-Subsampling", "2X"],
        ["-AutoSelect=0", "-QualityLevel", "6", "-FullColor"],
    ),
    "low": (  # hotspot / WAN
        0,
        ["-Quality", "40", "-Subsampling", "4X"],
        ["-AutoSelect=0", "-QualityLevel", "2", "-FullColor"],
    ),
}


def ssh(
    host: str, command: str, stdin: str | None = None
) -> subprocess.CompletedProcess:
    """Run a command on Euler with key login.

    Args:
        host: ssh host alias.
        command: bash command to run on the login node.
        stdin: text to send to the command.

    Returns:
        The finished process. Return code 255 means no connection.
    """
    return subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", host, command],
        input=stdin,
        capture_output=True,
        text=True,
        check=False,
    )


def find_viewer(override: str | None) -> str | None:
    """Find a TigerVNC or TurboVNC Viewer on this machine.

    On macOS TigerVNC comes first: the TurboVNC Viewer crashes at start in about
    half of the launches on recent macOS (SIGABRT in the menu bar code).

    Args:
        override: path given with --viewer, used as is.

    Returns:
        Path to the viewer, or None if not found. A path that contains
        "turbovnc" is treated as the TurboVNC Viewer, anything else as TigerVNC.
    """
    if override:
        return override
    tiger_mac = "TigerVNC.app/Contents/MacOS/vncviewer"
    candidates = []
    if sys.platform == "darwin":
        candidates += [
            f"/Applications/{tiger_mac}",
            str(Path.home() / "Applications" / tiger_mac),
        ]
    candidates += ["/opt/TurboVNC/bin/vncviewer"]
    candidates += sorted(glob.glob("C:/Program Files/TurboVNC/vncviewer*.exe"))
    candidates += sorted(glob.glob("C:/Program Files/TurboVNC/vncviewer*.bat"))
    candidates += sorted(glob.glob("C:/Program Files/TigerVNC/vncviewer*.exe"))
    for path in candidates:
        if os.path.exists(path):
            return path
    return shutil.which("vncviewer")


def local_screen_size() -> str:
    """Return this screen's size in UI points as WxH, or 1920x1080 if unknown.

    Uses tkinter, which some Python builds lack. The viewer then still resizes
    the remote desktop to its window.
    """
    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        size = f"{root.winfo_screenwidth()}x{root.winfo_screenheight()}"
        root.destroy()
        return size
    except Exception:
        return "1920x1080"


def measure_link(host: str) -> float:
    """Measure the download speed from Euler through ssh, in Mbit/s.

    Sends 4 MB of random data (not compressible) and subtracts the time of an
    empty ssh call, so connection setup does not count.
    """
    size = 4_000_000
    start = time.perf_counter()
    ssh(host, "true")
    setup = time.perf_counter() - start
    start = time.perf_counter()
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", host, f"head -c {size} /dev/urandom"],
        capture_output=True,
        check=False,
    )
    transfer = max(time.perf_counter() - start - setup, 1e-3)
    return 8 * len(result.stdout) / transfer / 1e6


def pick_quality(mbit: float) -> str:
    """Return the best quality preset that the link speed supports."""
    for name, (min_mbit, *_) in QUALITY.items():
        if mbit >= min_mbit:
            return name
    return "low"


def free_local_port() -> int:
    """Return a free TCP port on this machine for the tunnel."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def port_listening(port: int) -> bool:
    """Check if the tunnel still listens on localhost:port, without connecting.

    A test connection would reach Xvnc and could reset its idle timer. With an
    ssh ControlMaster the forward lives in the master, so the tunnel process
    itself is no sign of life either.
    """
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return True
        return False


def remote_path(path: str) -> str:
    """Quote a path for bash on Euler. A leading ~ becomes $HOME."""
    if path.startswith("~"):
        path = "$HOME" + path[1:]
    return f'"{path}"'


def install(args: argparse.Namespace) -> None:
    """Clone TorchCAD on Euler (if missing) and pip install it into a .venv."""
    repo = remote_path(args.repo)
    command = f"""set -e
module load stack/2025-06 gcc/12.2.0 python
[ -d {repo} ] || git clone https://github.com/IDEALLab/TorchCAD.git {repo}
cd {repo}
[ -d .venv ] || python -m venv .venv
. .venv/bin/activate
pip install -e '.[all]'"""
    sys.exit(subprocess.run(["ssh", "-t", args.host, command], check=False).returncode)


def start_job(args: argparse.Namespace, launch_id: str) -> tuple[str, str]:
    """Install the node tools (if needed), submit the job. Return (job id, encrypted password)."""
    password = secrets.token_hex(4)  # VNC passwords use 8 characters at most
    setup = (HERE / "setup_tools.sh").read_text()
    result = ssh(args.host, f"bash -s -- {password} {launch_id}", stdin=setup)
    if result.returncode != 0:
        sys.exit(f"euler-gui: setup on Euler failed:\n{result.stderr}")
    print(result.stderr, end="")
    encpass = result.stdout.strip().splitlines()[-1].removeprefix("ENCPASS=")
    fit = (HERE / "fit_window.py").read_text()
    ssh(args.host, f"cat > {BASE}/opt/fit_window.py", stdin=fit)

    job_vars = "\n".join(
        [
            "#!/bin/bash -l",
            f"REPO={remote_path(args.repo)}",
            f"SRC={remote_path(args.src) if args.src else ''}",
            f"GEOM={args.geometry}",
            f"IDLE={args.idle}",
            f'PASSFILE="{BASE}/jobs/{launch_id}.passwd"',
            f'INFO="{BASE}/jobs/{launch_id}.info"',
        ]
    )
    job_script = job_vars + "\n" + (HERE / "job.sh").read_text()
    sbatch = (
        f"sbatch --parsable --job-name=torchcad-gui --gpus={GPUS[args.gpu]} "
        f"--cpus-per-task={args.cpus} --mem-per-cpu={args.mem} --time={args.time} "
        f"--output={BASE}/jobs/%j.log"
    )
    result = ssh(args.host, sbatch, stdin=job_script)
    if result.returncode != 0:
        sys.exit(f"euler-gui: sbatch failed:\n{result.stderr}")
    return result.stdout.strip(), encpass


def wait_for_node(
    args: argparse.Namespace, job: str, launch_id: str
) -> tuple[str, int]:
    """Wait until the job runs and Xvnc is up. Return (node, VNC port)."""
    while True:
        result = ssh(
            args.host,
            f"cat {BASE}/jobs/{launch_id}.info 2>/dev/null || squeue -h -j {job} -o %T",
        )
        out = result.stdout.strip()
        if result.returncode == 255:
            print("\neuler-gui: no connection to Euler, retrying")
        elif out.startswith("eu-"):
            node, port = out.split()
            return node, int(port)
        elif out in ("PENDING", "CONFIGURING", "RUNNING"):
            print(f"\reuler-gui: job {job} {out} ...", end="", flush=True)
        else:
            log = ssh(args.host, f"tail -20 {BASE}/jobs/{job}.log").stdout
            sys.exit(f"\neuler-gui: job {job} is gone. Log:\n{log}")
        time.sleep(3)


def open_tunnel(host: str, local_port: int, node: str, port: int) -> subprocess.Popen:
    """Forward localhost:local_port to node:port through the login node."""
    return subprocess.Popen([
        "ssh", "-N", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
        "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
        "-L", f"{local_port}:{node}:{port}", host,
    ])  # fmt: skip


def write_password_file(encpass: str) -> str:
    """Write the encrypted VNC password to a private temporary file for TigerVNC.

    Args:
        encpass: the VNC password file content as hex, from setup_tools.sh.

    Returns:
        Path to the file (mode 600). The caller deletes it.
    """
    handle, path = tempfile.mkstemp(prefix="euler-gui-", suffix=".passwd")
    with os.fdopen(handle, "wb") as file:
        file.write(bytes.fromhex(encpass))
    return path


def open_viewer(
    viewer: str | None,
    encpass: str,
    password_file: str,
    local_port: int,
    quality: str,
) -> None:
    """Start the VNC viewer with the password, or print where to connect.

    Both viewers resize the remote desktop to their window and use the JPEG
    preset for the link speed.

    Args:
        viewer: viewer path from find_viewer, or None.
        encpass: the VNC password file content as hex (TurboVNC).
        password_file: the same password as a file (TigerVNC).
        local_port: local end of the tunnel.
        quality: key of QUALITY.
    """
    if not viewer:
        print(
            f"euler-gui: no VNC viewer found. Connect a VNC viewer to localhost:{local_port}"
        )
        return
    _, turbo_flags, tiger_flags = QUALITY[quality]
    if "turbovnc" in viewer.lower():
        # On macOS and Linux, /opt/TurboVNC/bin/vncviewer is a shell script without #!.
        command = [viewer] if os.name == "nt" else ["sh", viewer]
        command += ["-EncPassword", encpass, *turbo_flags]
    else:
        command = [viewer, "-PasswordFile", password_file, *tiger_flags]
    subprocess.Popen(
        [*command, f"localhost::{local_port}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def run(args: argparse.Namespace) -> None:
    """Submit the GUI job, connect the viewer, and wait. Ctrl-C cancels the job."""
    viewer = find_viewer(args.viewer)
    quality = args.quality
    if quality == "auto":
        mbit = measure_link(args.host)
        quality = pick_quality(mbit)
        print(f"euler-gui: link {mbit:.0f} Mbit/s, {quality} image quality")
    print(f"euler-gui: desktop {args.geometry}, resized to the viewer window")
    launch_id = secrets.token_hex(6)
    job, encpass = start_job(args, launch_id)
    password_file = write_password_file(encpass)
    print(f"euler-gui: job {job} submitted, log in {BASE}/jobs/{job}.log")
    tunnel = None
    forward = ""
    job_ended = False
    try:
        node, port = wait_for_node(args, job, launch_id)
        local_port = free_local_port()
        forward = f"{local_port}:{node}:{port}"
        tunnel = open_tunnel(args.host, local_port, node, port)
        print(f"\neuler-gui: GUI on {node}, VNC at localhost:{local_port}")
        print("euler-gui: the GUI takes about 30 s to load. Ctrl-C here ends the job.")
        print(f"euler-gui: closing the viewer ends the job after {args.idle} s.")
        time.sleep(2)
        if not args.no_viewer:
            open_viewer(viewer, encpass, password_file, local_port, quality)

        # Stay alive until the job ends. Restore the tunnel and viewer after a drop.
        while True:
            time.sleep(10)
            result = ssh(args.host, f"squeue -h -j {job} -o %T")
            if result.returncode == 255:
                print("euler-gui: no connection to Euler, retrying")
                continue
            if not result.stdout.strip():
                print(f"euler-gui: job {job} ended")
                job_ended = True
                return
            if not port_listening(local_port):
                tunnel = open_tunnel(args.host, local_port, node, port)
                time.sleep(2)
                print("euler-gui: tunnel restored")
                if not args.no_viewer:
                    open_viewer(viewer, encpass, password_file, local_port, quality)
    except KeyboardInterrupt:
        print("\neuler-gui: stopped by Ctrl-C")
    finally:
        os.remove(password_file)
        # Any exit other than "job ended" (Ctrl-C, an error) must not leave a GPU job.
        if not job_ended:
            print(f"euler-gui: cancelling job {job}")
            ssh(args.host, f"scancel {job}")
        if tunnel is not None:
            tunnel.terminate()
            # With an ssh ControlMaster the forward lives in the master: remove it there.
            subprocess.run(
                ["ssh", "-O", "cancel", "-L", forward, args.host],
                capture_output=True,
                check=False,
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", nargs="?", choices=["run", "install"], default="run")
    parser.add_argument(
        "--gpu", choices=sorted(GPUS), default="4090", help="GPU type (default 4090)"
    )
    parser.add_argument(
        "--host", default="euler", help="ssh host alias (default euler)"
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("TORCHCAD_EULER_REPO", "~/TorchCAD"),
        help="TorchCAD checkout with .venv on Euler (default $TORCHCAD_EULER_REPO or ~/TorchCAD)",
    )
    parser.add_argument(
        "--src", help="other checkout on Euler to run; goes first on PYTHONPATH"
    )
    parser.add_argument("--branch", help="short for --src $SCRATCH/torchcad-BRANCH")
    parser.add_argument(
        "--time", default="01:00:00", help="Slurm time limit (default 01:00:00)"
    )
    parser.add_argument("--cpus", default=8, type=int, help="CPUs (default 8)")
    parser.add_argument("--mem", default="4G", help="memory per CPU (default 4G)")
    parser.add_argument(
        "--geometry",
        default="auto",
        help="start size of the VNC desktop, WxH (default: this screen's size)",
    )
    parser.add_argument(
        "--quality",
        choices=["auto", *QUALITY],
        default="auto",
        help="JPEG quality (default auto: measured link speed)",
    )
    parser.add_argument(
        "--idle",
        default=600,
        type=int,
        help="end the job after S s without viewer (default 600)",
    )
    parser.add_argument(
        "--viewer", help="path to a TigerVNC or TurboVNC Viewer, if not found"
    )
    parser.add_argument(
        "--no-viewer", action="store_true", help="do not start a viewer"
    )
    args = parser.parse_args()
    if args.geometry == "auto":
        args.geometry = local_screen_size()
    if args.branch:
        args.src = f"$SCRATCH/torchcad-{args.branch}"
    if args.command == "install":
        install(args)
    else:
        run(args)


if __name__ == "__main__":
    main()

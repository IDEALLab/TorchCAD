# Runs on the Euler login node: euler_gui.py pipes it to `bash -s -- PASSWORD LAUNCH_ID`.
# Installs TurboVNC, VirtualGL and helpers in $SCRATCH (again after a scratch purge),
# writes the VNC password file for this launch and prints it encrypted for the viewer.
# Messages go to stderr, stdout carries only the ENCPASS line.
set -e
BASE=$SCRATCH/torchcad-euler-gui
OPT=$BASE/opt
mkdir -p "$OPT" "$BASE/jobs"
cd "$OPT"

# Each tool is unpacked into NAME.tmp and renamed when complete, so an
# interrupted install never looks finished.
start() {
  echo "euler-gui: installing $1 in $OPT" >&2
  rm -rf "$1.tmp"
  mkdir -p "$1.tmp"
  cd "$1.tmp"
}
finish() {
  cd "$OPT"
  mv "$1.tmp" "$1"
}

if [ ! -d turbovnc ]; then
  start turbovnc
  curl -sSL -o turbovnc.deb https://github.com/TurboVNC/turbovnc/releases/download/3.3.1/turbovnc_3.3.1_amd64.deb
  dpkg-deb -x turbovnc.deb root
  finish turbovnc
fi

# Mesa swrast DRI driver: gives Xvnc a GLX extension, which VirtualGL's EGL back end needs.
if [ ! -d mesa ]; then
  start mesa
  apt-get download libgl1-mesa-dri >/dev/null
  dpkg-deb -x libgl1-mesa-dri_*.deb root
  finish mesa
fi

# VirtualGL runs the GUI's OpenGL on the GPU (EGL) and copies the frames into Xvnc.
# libXv and libGLU are missing on the nodes.
if [ ! -d virtualgl ]; then
  start virtualgl
  curl -sSL -o virtualgl.deb https://github.com/VirtualGL/virtualgl/releases/download/3.1.5/virtualgl_3.1.5_amd64.deb
  apt-get download libxv1 libglu1-mesa >/dev/null
  for f in virtualgl.deb libxv1_*.deb libglu1-mesa_*.deb; do dpkg-deb -x "$f" root; done
  finish virtualgl
fi

# python-xlib for fit_window.py (Xvnc has no window manager).
if [ ! -d pylib ]; then
  start pylib
  module load stack/2025-06 gcc/12.2.0 python >/dev/null 2>&1
  python -m pip install -q --disable-pip-version-check --target . python-xlib >/dev/null 2>&1
  finish pylib
fi

umask 077
echo "$1" | turbovnc/root/opt/TurboVNC/bin/vncpasswd -f > "$BASE/jobs/$2.passwd"
echo "ENCPASS=$(xxd -c 256 -ps "$BASE/jobs/$2.passwd")"

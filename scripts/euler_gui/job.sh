# Slurm job: Xvnc on a free display, then `torchcad gui` on the GPU through VirtualGL.
# euler_gui.py prepends the shebang and REPO, SRC, GEOM, IDLE, PASSFILE, INFO.
OPT=$SCRATCH/torchcad-euler-gui/opt

cd "$REPO"
. .venv/bin/activate
if [ -n "$SRC" ]; then
  [ -d "$SRC/torchcad" ] || { echo "no torchcad/ in $SRC"; exit 1; }
  export PYTHONPATH=$SRC
fi

# No mesa module: VirtualGL needs the system (NVIDIA) GL libraries.
module load stack/2025-06 gcc/12.2.0 xcb-util-cursor/0.1.4
V=$OPT/virtualgl/root
export PATH=$V/opt/VirtualGL/bin:$PATH
export LD_LIBRARY_PATH=$V/usr/lib:$V/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export TORCHCAD_GUI_DEVICE=cuda

# Xvnc exits after $IDLE s with no viewer connected. Try displays until one is free.
for d in $(seq 20 79); do
  "$OPT/turbovnc/root/opt/TurboVNC/bin/Xvnc" ":$d" -rfbauth "$PASSFILE" -securitytypes VNC \
    -geometry "$GEOM" -depth 24 -nolisten tcp -alwaysshared -idletimeout "$IDLE" \
    -dridir "$OPT/mesa/root/usr/lib/x86_64-linux-gnu/dri" &
  XPID=$!
  sleep 2
  kill -0 $XPID 2>/dev/null && break
done
echo "$(hostname) $((5900 + d))" > "$INFO"
export DISPLAY=:$d

PYTHONPATH=$OPT/pylib python "$OPT/fit_window.py" &
FITPID=$!
vglrun -d egl torchcad gui &
GUIPID=$!

# End the job when Xvnc (idle timeout) or the GUI exits.
wait -n $XPID $GUIPID
echo "euler-gui: Xvnc or GUI exited, ending job"
kill $FITPID $GUIPID $XPID 2>/dev/null

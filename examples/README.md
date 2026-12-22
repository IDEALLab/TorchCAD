# Examples

**[quickstart](quickstart)**: a bracket and a cap in two files, placed in `assembly.yaml` with a touch constraint and an interference check.

<img src="quickstart/quickstart.png" alt="A cap with a round hole sits on a bracket, around its boss" width="600">

**[cst_wing](cst_wing)**: an aircraft wing with a CST airfoil, whose chord, centerline and twist are formulas along the span. It needs the `aero` extra: `pip install -e ".[aero]"`.

<img src="cst_wing/cst_wing.png" alt="A flat, tapered wing that bows aft at mid-span" width="600">

## Run an example

From the root of the repository, with `pip install -e ".[meshing,gui]"`:

```bash
# load in Python
python -c "from torchcad import CADProgram; print(CADProgram.load_from_yaml('examples/quickstart/assembly.yaml').evaluate_constraints())"

# write a mesh, images of every side and a summary to out/
torchcad snapshot examples/quickstart/assembly.yaml out/

# open in the GUI
python -m torchcad.gui examples/quickstart/assembly.yaml
```

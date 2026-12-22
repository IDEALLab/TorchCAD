# Examples

**[quickstart](quickstart)**: a bracket and a cap in two files, placed in `assembly.yaml` with a touch constraint and an interference check.

<img src="quickstart/quickstart.png" alt="A cap with a round hole sits on a bracket, around its boss" width="600">

**[bearing_block](bearing_block)**: a pillow block and a shaft in one file, with a coaxial and a touch constraint and an interference check along the insertion path.

<img src="bearing_block/bearing_block.png" alt="A shaft with a collar, partly inserted in the bore of a pillow block" width="600">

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

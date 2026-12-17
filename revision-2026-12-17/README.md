# Reproducibility resources for the revised manuscript (2026-12-17)

Resonant suppression of the π-type Josephson component in a Kitaev-ladder junction — Cheng-Rong Xie, Hiroki Tsuchiura, Yukio Tanaka.

This snapshot accompanies the five-figure JPSJ revision. The original seven-figure resources remain at the repository root and in release `submission-2026-10-10`. Historical filenames are preserved; the figure numbers below refer to the revised manuscript.

| Revised figure | Archived export | Source / workflow |
|---|---|---|
| 1 | figures/SIS_junction1.png | Junction schematic, unchanged |
| 2 | figures/fig2_discontinuous_CPR_20261215.pdf | plot_fig2_discontinuous_CPR_20261215.py; classification array and dressed-resonance CSV |
| 3 | figures/fig4_resonance_energy_singlecolumn.pdf | make_fig4_single_column.py; figure4_data.npz |
| 4 | figures/fig5_clamping_largefont.pdf | make_fig5_current_cancellation.py; analytic isolated-mode spectrum |
| 5 | figures/fig6_topology_largefont.pdf | Isolated-ladder topology export; earlier generator in ../code/make_fig8_topophase.py |

## Data and code

- `fig2_finiteT_uniform_grid_20261215_classes.npz`: archived classification grid used for revised Fig. 2.
- `dressed_resonance_curves_semiinfinite_20261213.csv`: dressed resonance curves used for Fig. 2.
- `figure4_data.npz`: original combined-figure arrays reused for the two panels of revised Fig. 3.
- `verify_unified_three_mode_projection_20261216.py`: projected-model checks of spectral decomposition, residual finite-energy coupling and general-phase behavior. Its internal equation labels follow the original calculation notes.

Fig. 2 redraws the archived classifications and curves rather than recomputing the full semi-infinite transport scan. The original release supplies additional finite-BdG and recursive Green-function implementations. The checks concern the projected model.

## Redrawing

From this directory use Python with NumPy, SciPy and Matplotlib (see the original repository requirements for the earlier tested environment). To preserve the archived figure exports:

```sh
mkdir -p generated
python plot_fig2_discontinuous_CPR_20261215.py > generated/fig2.jsonl
python make_fig4_single_column.py --output generated/fig3.pdf
python make_fig5_current_cancellation.py > generated/fig4.json
python verify_unified_three_mode_projection_20261216.py > generated/projected_checks.json
```

Fig. 2 writes a PDF in the system temporary directory and emits a JSON record containing the PDF bytes. Fig. 4 emits a JSON record with the PDF bytes in its `base64` field. Recover the files with:

```python
import base64, json
from pathlib import Path
p = Path("generated")
for line in (p / "fig2.jsonl").read_text().splitlines():
    record = json.loads(line)
    if "data" in record:
        (p / "fig2.pdf").write_bytes(base64.b64decode(record["data"]))
record = json.loads((p / "fig4.json").read_text().splitlines()[-1])
(p / "fig4.pdf").write_bytes(base64.b64decode(record["base64"]))
```

`SHA256SUMS` records the source and export checksums. PDF metadata may differ between redraws. The original release remains available for provenance. No DOI is assigned to this snapshot.

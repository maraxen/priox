
import pathlib
import pytest
import numpy as np
from priox.io.parsing import dispatch, registry

# Create a dummy PDB file
PDB_CONTENT = """ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.500   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.000   1.500   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.500   2.500   0.000  1.00  0.00           O
ATOM      5  CB  ALA A   1       2.000  -1.000   1.000  1.00  0.00           C
"""

def test_rust_parser_registration():
    # Check if "pdb" maps to load_rust
    pdb_parser = registry.get_parser("pdb")
    assert pdb_parser.__name__ == "load_rust"

def test_rust_parsing_simple(tmp_path):
    pdb_file = tmp_path / "test.pdb"
    pdb_file.write_text(PDB_CONTENT)

    # Load using dispatch
    stream = dispatch.load_structure(pdb_file)
    proteins = list(stream)

    assert len(proteins) == 1
    prot = proteins[0]

    # Check coords
    # ProteinTuple uses standardized 37-atom representation
    assert prot.coordinates.shape == (1, 37, 3)

    assert prot.coordinates.shape[0] == 1 # 1 residue

    # Just check if we got data
    assert np.allclose(prot.aatype, [0]) # ALA is usually 0
    assert prot.chain_index[0] == 0 # A -> 0

    # Check that coordinates are populated for backbone
    # N=0, CA=1, C=2, CB=3, O=4 (approx order, checking mask)
    mask = prot.atom_mask[0]
    assert mask[0] == 1.0 # N
    assert mask[1] == 1.0 # CA
    assert mask[2] == 1.0 # C

    # Check if rust parser logic for chain selection works (passed via dispatch)

if __name__ == "__main__":
    # Setup registry manually if running directly
    # from priox.io.parsing import rust
    pass

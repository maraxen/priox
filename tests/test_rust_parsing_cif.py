
import pathlib
import pytest
import numpy as np
from priox.io.parsing import dispatch

# Minimal mmCIF content
CIF_CONTENT = """
data_1ALA
#
_entry.id   1ALA
#
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_comp_id
_atom_site.auth_asym_id
_atom_site.auth_atom_id
_atom_site.pdbx_PDB_model_num
ATOM   1 N  N   . ALA A 1 1 ? 0.000   0.000   0.000  1.00 0.00 1 ALA A N   1
ATOM   2 C  CA  . ALA A 1 1 ? 1.500   0.000   0.000  1.00 0.00 1 ALA A CA  1
ATOM   3 C  C   . ALA A 1 1 ? 2.000   1.500   0.000  1.00 0.00 1 ALA A C   1
ATOM   4 O  O   . ALA A 1 1 ? 1.500   2.500   0.000  1.00 0.00 1 ALA A O   1
ATOM   5 C  CB  . ALA A 1 1 ? 2.000  -1.000   1.000  1.00 0.00 1 ALA A CB  1
"""

def test_rust_parsing_cif(tmp_path):
    cif_file = tmp_path / "test.cif"
    cif_file.write_text(CIF_CONTENT)

    # Load using dispatch (infers 'cif')
    stream = dispatch.load_structure(cif_file)
    proteins = list(stream)

    assert len(proteins) == 1
    prot = proteins[0]

    assert prot.coordinates.shape == (1, 37, 3)
    assert prot.aatype[0] == 0 # ALA
    assert prot.chain_index[0] == 0

    # Check mask
    mask = prot.atom_mask[0]
    assert mask[0] == 1.0 # N
    assert mask[1] == 1.0 # CA

"""Rust-accelerated structure parsing."""

import logging
import pathlib
from typing import IO, Any

import numpy as np
from biotite.structure import AtomArray, AtomArrayStack
from biotite import structure

from priox.io.parsing.registry import ParsingError, register_parser
from priox.io.parsing.structures import ProcessedStructure
from priox.io.parsing.utils import (
    _process_chain_id,
    processed_structure_to_protein_tuples,
)

# Import the rust extension
try:
    from priox import priox_rust
except ImportError:
    priox_rust = None

logger = logging.getLogger(__name__)


def _rust_to_atom_array(  # noqa: C901
    coords: np.ndarray,
    res_ids: np.ndarray,
    res_names: np.ndarray,
    atom_names: np.ndarray,
    chain_ids: np.ndarray,
    elements: np.ndarray,
    ins_codes: np.ndarray,
    hetero: np.ndarray,
    b_factors: np.ndarray,
    occupancies: np.ndarray,
) -> AtomArray | AtomArrayStack:
    """Convert Rust output to Biotite AtomArray or AtomArrayStack."""

    num_models, num_atoms, _ = coords.shape

    if num_models > 1:
        array = AtomArrayStack(num_models, num_atoms)
        array.coord = coords
    else:
        array = AtomArray(num_atoms)
        array.coord = coords[0]

    # Set annotations
    # These are shared across models in AtomArrayStack (topology matches)
    array.res_id = res_ids
    # Convert object arrays to unicode string arrays for Biotite/Hydride compatibility
    array.res_name = res_names.astype("U")
    array.atom_name = atom_names.astype("U")
    array.chain_id = chain_ids.astype("U")
    array.element = elements.astype("U")
    array.ins_code = ins_codes.astype("U")
    array.hetero = hetero

    # Optional annotations
    array.set_annotation("b_factor", b_factors)
    array.set_annotation("occupancy", occupancies)

    # Infer bonds if possible (Rust parser doesn't return bonds yet)
    # Using biotite's connectivity inference
    # This might be slow for large structures, but necessary for Hydride.
    # Alternatively, we can skip if Hydride is not needed or handles it.
    # But usually we need bonds.

    return array

_SUPPORTED_FORMATS = ["pdb_rust", "cif_rust", "mmcif_rust"]
if priox_rust is not None:
    # Override standard formats if Rust extension is available
    _SUPPORTED_FORMATS.extend(["pdb", "cif", "mmcif"])

@register_parser(_SUPPORTED_FORMATS)
def load_rust(
    file_path: str | pathlib.Path | IO[str],
    chain_id: str | list[str] | None = None,
    *,
    extract_dihedrals: bool = False,
    populate_physics: bool = False,
    force_field_name: str = "ff14SB",
    add_hydrogens: bool = True, # For consistency with biotite parser
    remove_solvent: bool = True,
    **kwargs: Any,
):
    """Load structure using Rust parser."""
    if priox_rust is None:
        raise ImportError("priox_rust extension not available.")

    if not isinstance(file_path, (str, pathlib.Path)):
        # Rust parser currently only supports paths
        # If IO[str], we might need to write to temp file or support reading from string in Rust
        raise NotImplementedError("Rust parser currently only supports file paths, not file-like objects.")

    path_str = str(file_path)

    try:
        data = priox_rust.read_structure(path_str)
        (
            coords,
            res_ids,
            res_names,
            atom_names,
            chain_ids,
            elements,
            ins_codes,
            hetero,
            b_factors,
            occupancies
        ) = data

        # Convert to AtomArray
        atom_array = _rust_to_atom_array(
            coords, res_ids, res_names, atom_names, chain_ids, elements,
            ins_codes, hetero, b_factors, occupancies
        )

    except Exception as e:
         msg = f"Failed to parse structure from source: {file_path}. {e}"
         raise ParsingError(msg) from e

    # Post-processing (solvent, chain selection, hydrogens)
    # Similar to biotite.py load_structure_with_hydride logic

    # 1. Remove solvent
    if remove_solvent:
        solvent_mask = structure.filter_solvent(atom_array)
        if np.any(solvent_mask):
             if isinstance(atom_array, AtomArrayStack):
                 atom_array = atom_array[:, ~solvent_mask]
             else:
                 atom_array = atom_array[~solvent_mask]

    # 2. Select chain
    if chain_id is not None:
        atom_array, _ = _process_chain_id(atom_array, chain_id)

    # 3. Add hydrogens (uses Hydride, requires bonds)
    if add_hydrogens:
        # Hydride requires bonds. Infer if missing.
        if not atom_array.bonds:
            try:
                atom_array.bonds = structure.connect_via_residue_names(atom_array)
            except Exception as e:
                logger.warning("Failed to connect via residue names: %s. Falling back to distances.", e)
                atom_array.bonds = structure.connect_via_distances(atom_array)

        # Hydride also needs charge.
        if "charge" not in atom_array.get_annotation_categories():
             atom_array.set_annotation("charge", np.zeros(atom_array.array_length(), dtype=int))

        # Call hydride (we can import _add_hydrogens_to_structure from biotite.py or reimplement)
        # To avoid circular imports or duplication, let's reuse if possible, or reimplement light version.
        # Ideally we should factor out _add_hydrogens_to_structure to utils.py or chem.
        # For now, I'll assume we can use hydride directly or copy logic.
        # Importing from biotite.py might cycle if biotite.py imports rust.py (it doesn't yet).

        from priox.io.parsing.biotite import _add_hydrogens_to_structure
        atom_array = _add_hydrogens_to_structure(atom_array)

    # 4. Perturbation (Safety net)
    rng = np.random.default_rng(0)
    atom_array.coord += rng.normal(0, 0.001, atom_array.coord.shape)


    # Create ProcessedStructure
    if hasattr(atom_array, "res_id"):
        r_indices = atom_array.res_id
    else:
        # Should be there
        r_indices = np.zeros(atom_array.array_length(), dtype=np.int32)

    # Map chain_id strings to integers
    if hasattr(atom_array, "chain_id"):
        unique_chains = sorted(set(atom_array.chain_id))
        chain_map = {cid: i for i, cid in enumerate(unique_chains)}
        chain_ids_int = np.array([chain_map[cid] for cid in atom_array.chain_id], dtype=np.int32)
    else:
        chain_ids_int = np.zeros(atom_array.array_length(), dtype=np.int32)

    processed = ProcessedStructure(
        atom_array=atom_array,
        r_indices=r_indices,
        chain_ids=chain_ids_int,
    )

    return processed_structure_to_protein_tuples(
        processed,
        source_name=path_str,
        extract_dihedrals=extract_dihedrals,
        populate_physics=populate_physics,
        force_field_name=force_field_name,
    )

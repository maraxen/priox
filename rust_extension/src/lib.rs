use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3};
use pdbtbx::{StrictnessLevel, PDBError};
use pyo3::prelude::*;
use std::path::Path;

#[derive(FromPyObject)]
pub enum PyPath<'a> {
    Str(&'a str),
    Path(&'a PyAny),
}

/// Reads a PDB or mmCIF file and returns data for constructing a Biotite AtomArray/Stack.
#[pyfunction]
fn read_structure(
    py: Python,
    path: String,
) -> PyResult<(
    Py<PyArray3<f32>>,     // coords
    Py<PyArray1<i32>>,     // res_ids
    Py<PyArray1<PyObject>>,// res_names
    Py<PyArray1<PyObject>>,// atom_names
    Py<PyArray1<PyObject>>,// chain_ids
    Py<PyArray1<PyObject>>,// elements
    Py<PyArray1<PyObject>>,// ins_codes
    Py<PyArray1<bool>>,    // hetero
    Py<PyArray1<f32>>,     // b_factors
    Py<PyArray1<f32>>,     // occupancies
)> {
    // pdbtbx::open signature: open(path, strictness) -> Result<(PDB, Vec<PDBError>), PDBError>
    // Note: The signature might vary by version. Based on error "Vec<PDBError> doesn't implement Display",
    // it returned Ok((pdb, errors)).

    let result = pdbtbx::open(
        &path,
        StrictnessLevel::Loose,
    );

    let (pdb, _errors) = match result {
        Ok((pdb, errs)) => (pdb, errs),
        Err(e) => return Err(pyo3::exceptions::PyRuntimeError::new_err(format!("Failed to read structure {}: {:?}", path, e))),
    };

    if pdb.model_count() == 0 {
         return Err(pyo3::exceptions::PyValueError::new_err("Structure has no models"));
    }

    let atom_count = pdb.model(0).unwrap().atom_count();
    for i in 1..pdb.model_count() {
        if pdb.model(i).unwrap().atom_count() != atom_count {
             return Err(pyo3::exceptions::PyValueError::new_err(
                 format!("Inconsistent atom counts across models: Model 0 has {}, Model {} has {}",
                 atom_count, i, pdb.model(i).unwrap().atom_count())
             ));
        }
    }

    let first_model = pdb.model(0).unwrap();

    let mut res_ids: Vec<i32> = Vec::with_capacity(atom_count);
    let mut res_names: Vec<String> = Vec::with_capacity(atom_count);
    let mut atom_names: Vec<String> = Vec::with_capacity(atom_count);
    let mut chain_ids: Vec<String> = Vec::with_capacity(atom_count);
    let mut elements: Vec<String> = Vec::with_capacity(atom_count);
    let mut ins_codes: Vec<String> = Vec::with_capacity(atom_count);
    let mut hetero: Vec<bool> = Vec::with_capacity(atom_count);
    let mut b_factors: Vec<f32> = Vec::with_capacity(atom_count);
    let mut occupancies: Vec<f32> = Vec::with_capacity(atom_count);

    for chain in first_model.chains() {
        let cid = chain.id().to_string();
        for residue in chain.residues() {
            let rid = residue.serial_number() as i32;
            let rname = residue.name().unwrap_or("UNK").to_string();
            let icode = residue.insertion_code().map(|c| c.to_string()).unwrap_or_default();

            for atom in residue.atoms() {
                res_ids.push(rid);
                res_names.push(rname.clone());
                atom_names.push(atom.name().to_string());
                chain_ids.push(cid.clone());
                elements.push(atom.element().map(|e| e.symbol().to_string()).unwrap_or_default());
                ins_codes.push(icode.clone());
                hetero.push(atom.hetero());
                b_factors.push(atom.b_factor() as f32);
                occupancies.push(atom.occupancy() as f32);
            }
        }
    }

    // Extract coordinates for ALL models
    let model_count = pdb.model_count();
    let mut coords: Vec<f32> = Vec::with_capacity(model_count * atom_count * 3);

    for model in pdb.models() {
        for atom in model.atoms() {
            coords.push(atom.x() as f32);
            coords.push(atom.y() as f32);
            coords.push(atom.z() as f32);
        }
    }

    // Create Numpy arrays
    // Use PyArray1 for flat coords then reshape
    let coords_flat = PyArray1::from_vec(py, coords);
    let coords_array = coords_flat.reshape((model_count, atom_count, 3)).unwrap().to_owned();

    let res_ids_array = PyArray1::from_vec(py, res_ids);
    let hetero_array = PyArray1::from_vec(py, hetero);
    let b_factors_array = PyArray1::from_vec(py, b_factors);
    let occupancies_array = PyArray1::from_vec(py, occupancies);

    let res_names_py: Vec<PyObject> = res_names.iter().map(|s| s.into_py(py)).collect();
    let res_names_array = PyArray1::from_vec(py, res_names_py);

    let atom_names_py: Vec<PyObject> = atom_names.iter().map(|s| s.into_py(py)).collect();
    let atom_names_array = PyArray1::from_vec(py, atom_names_py);

    let chain_ids_py: Vec<PyObject> = chain_ids.iter().map(|s| s.into_py(py)).collect();
    let chain_ids_array = PyArray1::from_vec(py, chain_ids_py);

    let elements_py: Vec<PyObject> = elements.iter().map(|s| s.into_py(py)).collect();
    let elements_array = PyArray1::from_vec(py, elements_py);

    let ins_codes_py: Vec<PyObject> = ins_codes.iter().map(|s| s.into_py(py)).collect();
    let ins_codes_array = PyArray1::from_vec(py, ins_codes_py);

    Ok((
        coords_array,
        res_ids_array.to_owned(),
        res_names_array.to_owned(),
        atom_names_array.to_owned(),
        chain_ids_array.to_owned(),
        elements_array.to_owned(),
        ins_codes_array.to_owned(),
        hetero_array.to_owned(),
        b_factors_array.to_owned(),
        occupancies_array.to_owned(),
    ))
}

#[pymodule]
fn priox_rust(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_structure, m)?)?;
    Ok(())
}

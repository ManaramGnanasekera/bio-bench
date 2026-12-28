"""Chemistry helpers shared by training, the agent's tools and the evals.

One place for: parsing SMILES, stripping salts, fingerprints, descriptors, scaffolds.
Keeping it in one module means training and serving can never drift apart.
"""
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

DESC = ["MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
        "NumRotatableBonds", "RingCount", "FractionCSP3",
        "NumAromaticRings", "HeavyAtomCount"]
_DESC_FN = dict(Descriptors.descList)
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
_CHOOSER = rdMolStandardize.LargestFragmentChooser()

# similarity bands, taken from the Project 1 notebook
LOW_BELOW, HIGH_FROM = 0.4, 0.6


def parse(smiles):
    """Return a sanitised RDKit mol, or None if the text is empty or not valid SMILES."""
    if smiles is None:
        return None
    smiles = str(smiles).strip()
    if not smiles or len(smiles) > 1000:
        return None
    try:
        return Chem.MolFromSmiles(smiles)
    except Exception:
        return None


def parent(mol):
    """Largest fragment: strips counter-ions such as the Cl in a hydrochloride salt.
    Returns (parent_mol, was_stripped)."""
    p = _CHOOSER.choose(mol)
    return p, p.GetNumAtoms() != mol.GetNumAtoms()


def canonical(mol):
    return Chem.MolToSmiles(mol)


def fingerprint(mol):
    return _MORGAN.GetFingerprint(mol)


def descriptors(mol):
    return {n: float(_DESC_FN[n](mol)) for n in DESC}


def features(mol):
    """2048 Morgan bits + 10 descriptors = 2058 numbers (same recipe as Project 1)."""
    fp = np.array(fingerprint(mol), dtype=np.uint8)
    d = np.array([_DESC_FN[n](mol) for n in DESC], dtype=float)
    return np.hstack([fp, d])


def scaffold(mol):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return ""


def band(sim):
    if sim < LOW_BELOW:
        return "low"
    return "high" if sim >= HIGH_FROM else "medium"


def nearest(fp, ref_fps, k=3):
    sims = np.array(DataStructs.BulkTanimotoSimilarity(fp, ref_fps))
    order = np.argsort(-sims)[:k]
    return [(int(i), float(sims[i])) for i in order]

import logging
from multiprocessing import Pool
from typing import List

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, rdDistGeom
from rdkit.Chem.EnumerateStereoisomers import (
    EnumerateStereoisomers,
    StereoEnumerationOptions,
)
from roshambo2 import Roshambo2

logger = logging.getLogger(__name__)


def _enumerate_stereoisomers(rdmol, num_isomers=4, random_seed=109838974):
    opts = StereoEnumerationOptions(
        maxIsomers=num_isomers, rand=random_seed, unique=True, onlyUnassigned=True
    )
    return EnumerateStereoisomers(rdmol, options=opts)


def _embed_and_optimize_mol(rdmol, random_seed=109838974):
    if rdmol is None or rdmol.GetNumAtoms() == 0:
        return None
    rdmol = Chem.AddHs(rdmol)
    embed_id = AllChem.EmbedMolecule(
        rdmol, maxAttempts=1000, randomSeed=random_seed, enforceChirality=True
    )
    if embed_id != 0:
        return None
    AllChem.MMFFOptimizeMolecule(rdmol)
    return rdmol


def _generate_confs(rdmol, num_confs=30, num_cpus=1, random_seed=109838974):
    mol_name = rdmol.GetProp("_Name") if rdmol.HasProp("_Name") else "mol"
    args = rdDistGeom.ETKDGv3()
    args.randomSeed = random_seed
    args.clearConfs = True
    args.numThreads = num_cpus
    confs = rdDistGeom.EmbedMultipleConfs(rdmol, numConfs=num_confs, params=args)
    if len(confs) == 0:
        logger.warning(f"No conformers generated for {mol_name}")
    return rdmol


def _prep_rdmol(rdmol, num_isomers=4, num_confs=30, num_cpus=1, random_seed=109838974):
    if not rdmol:
        return []
    name = rdmol.GetProp("_Name") if rdmol.HasProp("_Name") else "mol"
    try:
        isomers = _enumerate_stereoisomers(rdmol, num_isomers=num_isomers, random_seed=random_seed)
        conformers = []
        for iso_ind, isomer in enumerate(isomers):
            iso_mol = _embed_and_optimize_mol(isomer, random_seed=random_seed)
            if iso_mol:
                iso_mol.SetProp("_Name", f"{name}_{iso_ind}")
                if num_confs:
                    iso_mol = _generate_confs(
                        iso_mol, num_confs=num_confs, num_cpus=num_cpus, random_seed=random_seed
                    )
                conformers.append(iso_mol)
        return conformers
    except Exception as e:
        logger.warning(f"Failed to prepare molecule {name}: {e}. Skipping.")
        return []


class RoshamboReward:
    def __init__(self, sdf_path: str, n_jobs: int = 4, num_confs: int = 25, num_isomers: int = 2):
        assert sdf_path is not None, "roshambo_sdf_path must be provided for roshambo2 task"
        self.sdf_path = sdf_path
        self.n_jobs = n_jobs
        self.num_confs = num_confs
        self.num_isomers = num_isomers

        supplier = Chem.SDMolSupplier(sdf_path)
        self.query_mol = supplier[0]
        assert self.query_mol is not None, f"Failed to read reference molecule from {sdf_path}"
        self._pool = Pool(processes=n_jobs)
        logger.info(f"Roshambo2 initialized with reference from {sdf_path}")

    def __call__(self, smiles_list: List[str]) -> List[float]:
        if isinstance(smiles_list, str):
            smiles_list = [smiles_list]

        mols = []
        for idx, smi in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(smi)
            if mol is not None and mol.GetNumAtoms() > 0:
                mol.SetProp("_Name", str(idx))
            mols.append(mol)

        valid_mols = [m for m in mols if m is not None and m.GetNumAtoms() > 0]

        if len(valid_mols) == 0:
            return [0.0] * len(smiles_list)

        # Prepare conformers in parallel
        input_data = [
            (mol, self.num_isomers, self.num_confs, 16)
            for mol in valid_mols
        ]
        results = self._pool.starmap(_prep_rdmol, input_data)

        mols_dataset = [item for sublist in results for item in sublist]

        if len(mols_dataset) == 0:
            return [0.0] * len(smiles_list)

        try:
            roshambo2_calc = Roshambo2(
                queries=self.query_mol,
                datasets=mols_dataset,
                color=True,
                n_cpus_prepare=self.n_jobs,
            )

            scores = roshambo2_calc.compute(
                backend="cuda",
                reduce_over_conformers=True,
                optim_mode="combination",
                write_scores=False,
            )
        except Exception as e:
            logger.warning(f"Roshambo2 batch error: {e}. Returning zero scores.")
            return [0.0] * len(smiles_list)

        df = next(iter(scores.values()))
        df["ID"] = df["name"].str.split("_").str[0].astype(int)
        df = df.sort_values(by=["ID", "tanimoto_combination"], ascending=[True, False])
        df = df.drop_duplicates(subset="ID", keep="first")
        tmp = pd.DataFrame({"ID": list(range(len(smiles_list)))})
        res = pd.merge(tmp, df, on="ID", how="left").fillna(0)
        return res["tanimoto_combination"].tolist()

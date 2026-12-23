#!/usr/bin/env python3
#
# This source file is part of the Alexandria Chemistry Toolkit.
#
# Copyright (C) 2026
#
# Developers:
#             Mohammad Mehdi Ghahremanpour,
#             Paul J. van Maaren,
#             David van der Spoel (Project leader)
#
# This program is free software; you can redistribute it and/or
# modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation; either version 2
# of the License, or (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program; if not, write to the Free Software
# Foundation, Inc., 51 Franklin Street, Fifth Floor,
# Boston, MA  02110-1301, USA.
#

"""
Tests of the atom types that get_mol_dict assigns with the rules of
atom_bond.xml: the types of ions (om for the oxygens of an anion, n1p and
n2p, o1p to o3p, s2p and s3p, p2p and p3p for cations), of silicon, arsenic
and selenium, and of the transition metal ions. They are skipped if RDKit
or xmltodict cannot be imported.
"""

import os, sys, tempfile, unittest

testDir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(testDir))
# The data files of this source tree, not those of an installation that
# the environment variable ACTDATA may point to
dataDir = os.path.join(os.path.dirname(os.path.dirname(testDir)), "share")

try:
    import xmltodict
    from rdkit import Chem
    from rdkit.Chem import AllChem
    import get_mol_dict
    available = True
except ImportError:
    available = False

# The atom types of a force field from before the types of ions were added
legacyTypes = { "h", "hc", "h1", "h2", "h3", "h4", "h5", "ha", "hn", "ho", "hs", "hp", "hw",
                "c1", "c2", "c3", "n1", "n2", "n3", "n4", "o1", "o2", "o3", "ow",
                "p1", "p2", "p3", "s1", "s2", "s3", "f", "cl", "br", "i", "si" }

@unittest.skipUnless(available, "RDKit or xmltodict not available")
class AtomTypeTest(unittest.TestCase):

    def setUp(self):
        self.actdata = os.environ.get("ACTDATA")
        os.environ["ACTDATA"] = dataDir
        self.cwd     = os.getcwd()
        # Not a directory with an atom_bond.xml of its own
        self.workDir = tempfile.mkdtemp()
        os.chdir(self.workDir)

    def tearDown(self):
        os.chdir(self.cwd)
        os.rmdir(self.workDir)
        if self.actdata is None:
            del os.environ["ACTDATA"]
        else:
            os.environ["ACTDATA"] = self.actdata

    def types(self, smiles:str, atomtypes=None):
        """
        Return the types of the atoms that are not hydrogen in the order of
        the SMILES, the types of the hydrogens, sorted, and the orders of
        the bonds between the other atoms by their types
        """
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.Compute2DCoords(mol)
        md  = get_mol_dict.MoleculeDict(atomtypes=atomtypes)
        self.assertTrue(md.analyse(mol, smiles, Chem.GetFormalCharge(mol)))
        heavy  = [ a["obtype"] for a in md.atoms if a["atomic_number"] != 1 ]
        hydro  = sorted(set(a["obtype"] for a in md.atoms if a["atomic_number"] == 1))
        orders = {}
        for ( ai, aj ), order in md.bonds.items():
            if md.atoms[ai-1]["atomic_number"] != 1 and md.atoms[aj-1]["atomic_number"] != 1:
                key = tuple(sorted([ md.atoms[ai-1]["obtype"], md.atoms[aj-1]["obtype"] ]))
                orders.setdefault(key, set()).add(float(order))
        return heavy, hydro, orders

    def check(self, smiles:str, heavy:str, hydro:str="", orders:dict={}, atomtypes=None):
        found = self.types(smiles, atomtypes)
        self.assertEqual(heavy.split(), found[0], msg=smiles)
        self.assertEqual(hydro.split(), found[1], msg=smiles)
        for key, order in orders.items():
            self.assertEqual({ order }, found[2].get(tuple(sorted(key))), msg="%s bond %s" % ( smiles, str(key) ))

    def test_rules(self):
        """ Every rule has a type for each atom of its pattern, of the element of that atom """
        for rule in get_mol_dict.get_atom_bond_xml():
            pattern = rule["pattern"]
            types   = rule[get_mol_dict.atomtypes]
            if len(types) > 1:
                self.assertEqual(pattern.GetNumAtoms(), len(types), msg=rule["name"])
            for k, atype in enumerate(types):
                self.assertGreater(int(atype["atomnumber"]), 0, msg=rule["name"])
                if pattern.GetAtomWithIdx(k).GetAtomicNum() > 0:
                    self.assertEqual(pattern.GetAtomWithIdx(k).GetAtomicNum(), int(atype["atomnumber"]),
                                     msg="%s atom %d" % ( rule["name"], k ))
            for bond in rule[get_mol_dict.bondtypes]:
                self.assertIsNotNone(pattern.GetBondBetweenAtoms(int(bond["ai"]), int(bond["aj"])),
                                     msg=rule["name"])

    def test_anions(self):
        """ The terminal oxygens of an anion are equivalent, with type om and bond order 1.5 """
        self.check("CC(=O)[O-]", "c3 c2 om om", "hc", { ( "c2", "om" ): 1.5 })
        self.check("OC(=O)[O-]", "o2 c2 om om", "ho", { ( "c2", "om" ): 1.5, ( "c2", "o2" ): 1 })
        self.check("[O-]C(=O)[O-]", "om c2 om om", "", { ( "c2", "om" ): 1.5 })
        self.check("[O-][N+](=O)[O-]", "om n2 om om", "", { ( "n2", "om" ): 1.5 })
        self.check("[O-]N=O", "om n2 om", "", { ( "n2", "om" ): 1.5 })
        self.check("[O-]S(=O)(=O)[O-]", "om s3 om om om", "", { ( "om", "s3" ): 1.5 })
        self.check("CS(=O)(=O)[O-]", "c3 s3 om om om", "h1", { ( "om", "s3" ): 1.5 })
        self.check("OS(=O)(=O)[O-]", "o3 s3 om om om", "ho", { ( "om", "s3" ): 1.5, ( "o3", "s3" ): 1 })
        self.check("CS(=O)[O-]", "c3 s3 om om", "h1", { ( "om", "s3" ): 1.5 })
        self.check("[O-]P(=O)([O-])[O-]", "om p3 om om om", "", { ( "om", "p3" ): 1.5 })
        self.check("COP(=O)([O-])[O-]", "c3 o3 p3 om om om", "h1", { ( "om", "p3" ): 1.5, ( "o3", "p3" ): 1 })
        self.check("COP(=O)(OC)[O-]", "c3 o3 p3 om o3 c3 om", "h1", { ( "om", "p3" ): 1.5 })
        self.check("[O-][As](=O)([O-])[O-]", "om as3 om om om", "", { ( "as3", "om" ): 1.5 })
        self.check("[O-][Se](=O)(=O)[O-]", "om se3 om om om", "", { ( "om", "se3" ): 1.5 })
        self.check("[OH-]", "om", "ho")
        self.check("C[O-]", "c3 om", "h1", { ( "c3", "om" ): 1 })
        # Two groups in one compound
        self.check("[O-]C(=O)C(=O)[O-]", "om c2 om c2 om om", "", { ( "c2", "om" ): 1.5, ( "c2", "c2" ): 1 })
        self.check("[NH3+]CC(=O)[O-]", "n4 c3 c2 om om", "h1 hn", { ( "c2", "om" ): 1.5 })

    def test_formal_charges_without_ion(self):
        """ Formal charges next to each other are no ion: these compounds keep their types """
        self.check("C[N+](=O)[O-]", "c3 n2 o2 o2", "h1", { ( "n2", "o2" ): 1.5 })
        self.check("C[N+](C)(C)[O-]", "c3 n4 c3 c3 o3", "h1")
        self.check("[O-][n+]1ccccc1", "o2 n2 c2 c2 c2 c2 c2", "h4 ha")
        self.check("C[S+](C)[O-]", "c3 s3 c3 o3", "h1")
        self.check("C[P+](C)(C)[O-]", "c3 p3 c3 c3 o3", "hc")
        self.check("[C-]#[O+]", "c1 o1")
        self.check("C[N+]#[C-]", "c3 n1 c1", "h1")
        self.check("CN=[N+]=[N-]", "c3 n2 n1 n2", "h1")
        self.check("O=[O+][O-]", "o2 o2 o2")

    def test_cations(self):
        self.check("[NH4+]", "n4", "hn")
        self.check("C=[NH2+]", "c2 n2p", "h1 hn", { ( "c2", "n2p" ): 2 })
        self.check("c1cc[nH+]cc1", "c2 c2 c2 n2p c2 c2", "h4 ha hn", { ( "c2", "n2p" ): 1.5 })
        self.check("CC#[NH+]", "c3 c1 n1p", "hc hn", { ( "c1", "n1p" ): 3 })
        self.check("c1ccccc1[N+]#N", "c2 c2 c2 c2 c2 c2 n1p n1", "ha")
        # The charge is shared by the nitrogens
        self.check("NC(N)=[NH2+]", "n2p c2 n2p n2p", "hn", { ( "c2", "n2p" ): 1.5 })
        self.check("CN(C)C(N)=[NH2+]", "c3 n2p c3 c2 n2p n2p", "h1 hn", { ( "c2", "n2p" ): 1.5, ( "c3", "n2p" ): 1 })
        self.check("CC(N)=[NH2+]", "c3 c2 n2p n2p", "hc hn", { ( "c2", "n2p" ): 1.5 })
        self.check("c1c[nH]c[nH+]1", "c2 c2 n2p c2 n2p", "h4 h5 hn", { ( "c2", "n2p" ): 1.5 })
        # Oxygen
        self.check("[OH3+]", "o3p", "ho")
        self.check("C[O+](C)C", "c3 o3p c3 c3", "h1")
        self.check("CC(=[OH+])C", "c3 c2 o2p c3", "hc ho", { ( "c2", "o2p" ): 2 })
        self.check("CC#[O+]", "c3 c1 o1p", "hc")
        # Sulfur and phosphorus
        self.check("C[S+](C)C", "c3 s3p c3 c3", "h1")
        self.check("C=[S+]C", "c2 s2p c3", "h1")
        self.check("C[P+](C)(C)C", "c3 p3p c3 c3 c3", "hc")
        self.check("C[P+](C)=O", "c3 p2p c3 o2", "hc")

    def test_water(self):
        """ Water has its own types, hydronium and hydrogen peroxide do not get them """
        self.check("O", "ow", "hw")
        self.check("[2H]O[2H]", "ow", "hw")
        self.check("OO", "o3 o3", "ho")
        self.check("C[OH2+]", "c3 o3p", "h1 ho")

    def test_silicon_arsenic_selenium(self):
        self.check("[SiH4]", "si3", "hsi")
        self.check("C[Si](C)(C)O[Si](C)(C)C", "c3 si3 c3 c3 o3 si3 c3 c3 c3", "hc")
        self.check("C=[Si](C)C", "c2 si2 c3 c3", "ha hc")
        self.check("[AsH3]", "as3", "has")
        self.check("C[As](C)(C)=O", "c3 as3 c3 c3 o2", "hc")
        self.check("[SeH2]", "se3", "hse")
        self.check("C[SeH]", "c3 se3", "hc hse")
        self.check("c1cc[se]c1", "c2 c2 c2 se2 c2", "ha")
        self.check("[Se]=C=[Se]", "se2 c1 se2")
        # Atoms without bonds
        self.check("[Si]", "si")
        self.check("[Si+4]", "Si4+")
        self.check("[As]", "as")
        self.check("[Se]", "se")

    def test_metal_ions(self):
        for element, charges in ( ( "V", [ 2, 3, 4, 5 ] ), ( "Cr", [ 2, 3, 6 ] ), ( "Mn", [ 2, 3, 4, 7 ] ),
                                  ( "Fe", [ 2, 3 ] ), ( "Co", [ 2, 3 ] ), ( "Ni", [ 2 ] ),
                                  ( "Cu", [ 1, 2 ] ), ( "Zn", [ 2 ] ) ):
            for charge in charges:
                name = "%s%s+" % ( element, str(charge) if charge > 1 else "" )
                self.check("[%s+%d]" % ( element, charge ), name)
            # The atom
            self.check("[%s]" % element, element.lower())
            self.assertIn(element, get_mol_dict.ionElements)
        self.check("[Zn+2].O", "Zn2+ ow", "hw")

    def test_metal_ion_files(self):
        """ An ion in a file gets the total charge, and makes no bonds to water """
        xyz = os.path.join(self.workDir, "fe.xyz")
        with open(xyz, "w") as outf:
            outf.write("1\niron\nFe 0 0 0\n")
        md = get_mol_dict.MoleculeDict()
        self.assertTrue(md.read("fe", xyz, "xyz", 3))
        self.assertEqual([ "Fe3+" ], [ a["obtype"] for a in md.atoms ])
        os.unlink(xyz)
        pdb = os.path.join(self.workDir, "zn.pdb")
        with open(pdb, "w") as outf:
            for i, ( elem, x, y, z, charge ) in enumerate([ ( "Zn", 0.0, 0.0, 0.0, "2+" ), ( "O", -2.1, 0.0, 0.0, "" ),
                                                            ( "H", -2.7, 0.76, 0.0, "" ), ( "H", -2.7, -0.76, 0.0, "" ) ]):
                outf.write("HETATM%5d %-4s MOL  %4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s%2s\n" %
                           ( i+1, elem, 1, x, y, z, elem, charge ))
            outf.write("END\n")
        md = get_mol_dict.MoleculeDict()
        self.assertTrue(md.read("zn", pdb, "pdb", 2))
        self.assertEqual([ "Zn2+", "ow", "hw", "hw" ], [ a["obtype"] for a in md.atoms ])
        self.assertEqual([ ( 3, 2 ), ( 4, 2 ) ], sorted(md.bonds))
        os.unlink(pdb)

    def test_force_field_types(self):
        """ With the atom types of a force field, the rules for other types are not used """
        self.check("CC(=O)[O-]", "c3 c2 o2 o2", "hc", { ( "c2", "o2" ): 1.5 }, atomtypes=legacyTypes)
        self.check("[O-]S(=O)(=O)[O-]", "o2 s3 o2 o2 o2", "", { ( "o2", "s3" ): 1.5 }, atomtypes=legacyTypes)
        self.check("[O-]P(=O)([O-])[O-]", "o3 p3 o3 o3 o3", "", { ( "o3", "p3" ): 1.5 }, atomtypes=legacyTypes)
        self.check("NC(N)=[NH2+]", "n2 c2 n2 n2", "hn", { ( "c2", "n2" ): 1.5 }, atomtypes=legacyTypes)
        self.check("c1cc[nH+]cc1", "c2 c2 c2 n2 c2 c2", "h4 ha hn", atomtypes=legacyTypes)
        self.check("C[O+](C)C", "c3 o3 c3 c3", "h1", atomtypes=legacyTypes)
        self.check("C[S+](C)C", "c3 s3 c3 c3", "h1", atomtypes=legacyTypes)
        self.check("C[P+](C)(C)C", "c3 p3 c3 c3 c3", "hc", atomtypes=legacyTypes)
        self.check("[SiH4]", "si", "ha", atomtypes=legacyTypes)
        self.check("O", "ow", "hw", atomtypes=legacyTypes)
        # One type for all hydrogens
        oneH = legacyTypes - { "hc", "h1", "h2", "h3", "h4", "h5", "ha", "hn", "ho", "hs", "hp", "hw" }
        mol  = Chem.AddHs(Chem.MolFromSmiles("CO"))
        AllChem.Compute2DCoords(mol)
        md   = get_mol_dict.MoleculeDict(atomtypes=oneH)
        self.assertTrue(md.analyse(mol, "methanol", 0))
        self.assertEqual([ "c3", "o3", "h", "h", "h", "h" ], [ a["obtype"] for a in md.atoms ])

    def test_forcefield_atomtypes(self):
        """ The particle types of a force field file """
        ff = os.path.join(self.workDir, "ff.xml")
        with open(ff, "w") as outf:
            outf.write('<?xml version="1.0"?>\n<alexandria_chemistry>\n  <particletypes>\n'
                       '    <particletype identifier="c3" type="Atom" description="carbon"/>\n'
                       '    <particletype identifier="c3_s" type="Shell" description="shell"/>\n'
                       '    <particletype identifier="om" type="Atom" description="oxygen"/>\n'
                       '  </particletypes>\n</alexandria_chemistry>\n')
        self.assertEqual({ "c3", "c3_s", "om" }, get_mol_dict.get_forcefield_atomtypes(ff))
        os.unlink(ff)

if __name__ == "__main__":
    unittest.main()

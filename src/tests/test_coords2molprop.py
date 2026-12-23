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
Tests of coords2molprop, that the compounds A and B of a dimer are found
from the residue numbers in pdb files and from the bonds in xyz files, see
https://github.com/AlexandriaChemistry/ACT/issues/691
They are skipped if RDKit or xmltodict cannot be imported.
"""

import os, shutil, subprocess, sys, tempfile, unittest
import xml.etree.ElementTree as ET

try:
    import rdkit, xmltodict
    available = True
except ImportError:
    available = False

testDir = os.path.dirname(os.path.abspath(__file__))
script  = os.path.join(os.path.dirname(testDir), "coords2molprop")
# The data files of this source tree, not those of an installation that
# the environment variable ACTDATA may point to
dataDir = os.path.join(os.path.dirname(os.path.dirname(testDir)), "share")

waterDimer = [ ( "O", 1, -0.067,  0.000,  1.494 ),
               ( "H", 1,  0.816,  0.000,  1.866 ),
               ( "H", 1,  0.069,  0.000,  0.539 ),
               ( "O", 2,  0.063,  0.000, -1.423 ),
               ( "H", 2, -0.407, -0.760, -1.772 ),
               ( "H", 2, -0.407,  0.760, -1.772 ) ]

def writePdb(fileName:str, atoms:list, charges:dict={}):
    """
    Write atoms as tuples of element, residue number and coordinates, with
    the formal charges of the ions, by element, in columns 79-80
    """
    with open(fileName, "w") as pdb:
        pdb.write("REMARK   Epot -20.5 kJ/mol\n")
        for i, ( elem, resnr, x, y, z ) in enumerate(atoms):
            charge = ""
            if elem in charges:
                charge = "%d%s" % ( abs(charges[elem]), "+" if charges[elem] > 0 else "-" )
            pdb.write("HETATM%5d %-4s MOL  %4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s%2s\n" %
                      ( i+1, elem, resnr, x, y, z, elem, charge ))
        pdb.write("END\n")

@unittest.skipUnless(available, "RDKit or xmltodict not available")
class Coords2MolpropTest(unittest.TestCase):

    def setUp(self):
        self.workDir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.workDir, ignore_errors=True)

    def run_script(self, inFile:str, chargeA:int=0, extra:list=[]):
        """ Return the exit code and the formula and atoms of the fragments """
        outFile = os.path.join(self.workDir, "out.xml")
        result  = subprocess.run([ sys.executable, script, "-i", inFile, "-nA", "a", "-nB", "b",
                                   "-qa", str(chargeA), "-o", outFile ] + extra,
                                 cwd=self.workDir, capture_output=True, text=True,
                                 env=dict(os.environ, PYTHONPATH=os.path.dirname(script),
                                          ACTDATA=dataDir))
        fragments = []
        if result.returncode == 0:
            for frag in ET.parse(outFile).getroot().iter("fragment"):
                fragments.append(( frag.get("formula"), frag.text.split() ))
        return result.returncode, fragments

    def test_water_dimer(self):
        pdb = os.path.join(self.workDir, "dimer.pdb")
        writePdb(pdb, waterDimer)
        self.assertEqual((0, [ ( "H2O", [ "1", "2", "3" ] ), ( "H2O", [ "4", "5", "6" ] ) ]),
                         self.run_script(pdb))

    def test_interleaved(self):
        """ The atoms of the residues do not have to be consecutive """
        pdb = os.path.join(self.workDir, "interleaved.pdb")
        writePdb(pdb, [ waterDimer[i] for i in [ 0, 3, 1, 2, 4, 5 ] ])
        self.assertEqual((0, [ ( "H2O", [ "1", "3", "4" ] ), ( "H2O", [ "2", "5", "6" ] ) ]),
                         self.run_script(pdb))

    def bonds(self):
        """ Return the bonds in the output """
        outFile = os.path.join(self.workDir, "out.xml")
        return sorted(( int(b.get("ai")), int(b.get("aj")) ) for b in ET.parse(outFile).getroot().iter("bond"))

    def test_ion_pair(self):
        """
        A compound without bonds between its atoms, NaCl with water. The
        ions have formal charges and are not bonded
        """
        pdb = os.path.join(self.workDir, "nacl_water.pdb")
        writePdb(pdb, [ ( "Na", 1,  0.0,  0.00, 0.0 ), ( "Cl", 1,  2.4,  0.00, 0.0 ),
                        ( "O",  2, -2.3,  0.00, 0.0 ), ( "H",  2, -2.9,  0.76, 0.0 ),
                        ( "H",  2, -2.9, -0.76, 0.0 ) ],
                 charges={ "Na": 1, "Cl": -1 })
        self.assertEqual((0, [ ( "ClNa", [ "1", "2" ] ), ( "H2O", [ "3", "4", "5" ] ) ]),
                         self.run_script(pdb))
        self.assertEqual([ ( 4, 3 ), ( 5, 3 ) ], self.bonds())

    def test_charged_ion(self):
        """ A sodium ion with water """
        pdb = os.path.join(self.workDir, "na_water.pdb")
        writePdb(pdb, [ ( "Na", 1,  0.0,  0.00, 0.0 ), ( "O",  2, -2.3,  0.00, 0.0 ),
                        ( "H",  2, -2.9,  0.76, 0.0 ), ( "H",  2, -2.9, -0.76, 0.0 ) ],
                 charges={ "Na": 1 })
        self.assertEqual((0, [ ( "Na+", [ "1" ] ), ( "H2O", [ "2", "3", "4" ] ) ]),
                         self.run_script(pdb, chargeA=1))
        self.assertEqual([ ( 3, 2 ), ( 4, 2 ) ], self.bonds())

    def guanidinium(self, n2:str, extra:list=[]):
        """
        The three bonds between carbon and nitrogen of guanidinium are
        equivalent, with bond order 1.5 from the entry in atom_bond.xml.
        n2 is the type of the nitrogens.
        """
        pdb = os.path.join(self.workDir, "guanidinium_water.pdb")
        writePdb(pdb, [ ( "C", 1, -0.007,  0.025, 0.0 ), ( "N", 1, -1.093, -0.750, 0.0 ),
                        ( "N", 1,  1.207, -0.528, 0.0 ), ( "N", 1, -0.136,  1.353, 0.0 ),
                        ( "H", 1,  2.067,  0.012, 0.0 ), ( "H", 1,  1.365, -1.531, 0.0 ),
                        ( "H", 1, -2.041, -0.385, 0.0 ), ( "H", 1, -1.056, -1.765, 0.0 ),
                        ( "H", 1, -1.033,  1.828, 0.0 ), ( "H", 1,  0.654,  1.991, 0.0 ),
                        ( "O", 2,  0.000,  0.000, 3.2 ), ( "H", 2,  0.760,  0.000, 3.8 ),
                        ( "H", 2, -0.760,  0.000, 3.8 ) ])
        self.assertEqual((0, [ ( "CH6N3+", [ str(i) for i in range(1, 11) ] ),
                               ( "H2O", [ "11", "12", "13" ] ) ]),
                         self.run_script(pdb, chargeA=1, extra=extra))
        root   = ET.parse(os.path.join(self.workDir, "out.xml")).getroot()
        orders = { ( int(b.get("ai")), int(b.get("aj")) ): float(b.get("bondorder"))
                   for b in root.iter("bond") }
        self.assertEqual(11, len(orders))
        for bond, order in orders.items():
            self.assertEqual(1.5 if 1 in bond else 1, order, msg="bond %s" % str(bond))
        obtypes = [ a.get("obtype") for a in root.iter("atom") ]
        self.assertEqual([ "c2" ] + [ n2 ]*3 + [ "hn" ]*6 + [ "ow", "hw", "hw" ], obtypes)

    def test_guanidinium(self):
        """ The nitrogens share the charge and have the type n2p """
        self.guanidinium("n2p")

    def test_guanidinium_force_field(self):
        """ A force field without the type n2p gets n2 with the option -ff """
        ff = os.path.join(self.workDir, "ff.xml")
        with open(ff, "w") as outf:
            outf.write('<?xml version="1.0"?>\n<alexandria_chemistry>\n  <particletypes>\n')
            for ptype in [ "c2", "n2", "hn", "ow", "hw" ]:
                outf.write('    <particletype identifier="%s" type="Atom" description="%s"/>\n' % ( ptype, ptype ))
            outf.write('  </particletypes>\n</alexandria_chemistry>\n')
        self.guanidinium("n2", [ "-ff", ff ])

    def test_xyz(self):
        """ Without residues the compounds are found from the bonds """
        xyz = os.path.join(self.workDir, "dimer.xyz")
        with open(xyz, "w") as outf:
            outf.write("%d\nEpot -20.5 kJ/mol\n" % len(waterDimer))
            for elem, _, x, y, z in waterDimer:
                outf.write("%s %g %g %g\n" % ( elem, x, y, z ))
        self.assertEqual((0, [ ( "H2O", [ "1", "2", "3" ] ), ( "H2O", [ "4", "5", "6" ] ) ]),
                         self.run_script(xyz))

    def test_three_residues(self):
        """ A dimer should have two compounds """
        pdb = os.path.join(self.workDir, "trimer.pdb")
        writePdb(pdb, waterDimer + [ ( elem, 3, x + 3, y, z ) for elem, _, x, y, z in waterDimer[:3] ])
        self.assertNotEqual(0, self.run_script(pdb)[0])

if __name__ == "__main__":
    unittest.main()

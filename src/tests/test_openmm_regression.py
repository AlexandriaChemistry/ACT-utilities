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
The OpenMM interface in act_openmm.py for periodic systems, with a cut-off,
PME and LJPME. ACT itself has no periodic systems to compare with, see
test_openmm_potentials.py for the comparison without cut-off. Instead

- the energy of each force of boxes of water is compared with reference
  values, in refdata/openmm_regression.json, that were made with the
  interface before the energy expressions moved to the force field file
  (https://github.com/AlexandriaChemistry/ACT/issues/1710). A change of
  the interface that should not change the energies is checked this way.
  Run with the environment variable ACT_UPDATE_OPENMM_REFERENCE set to
  write the reference values again, after a change that is meant to
  change them.
- the energy of a water dimer in a large box with PME is that without
  cut-off, which tests the corrections for the excluded pairs.

The tests are skipped if OpenMM cannot be imported, the alexandria program
cannot be found (PATH or ACT_ALEXANDRIA) or the test data of ACT cannot be
found (ACT_TESTDATA), unless ACT_REQUIRE_OPENMM is set, then they fail.
"""

import json, os, shutil, sys, tempfile, unittest

try:
    import openmm
    haveOpenMM = True
except ImportError:
    haveOpenMM = False

testDir    = os.path.dirname(os.path.abspath(__file__))
testData   = os.environ.get("ACT_TESTDATA", "")
spce       = os.path.join(testData, "forcefields", "SPCE.xml")
haveData   = os.path.exists(spce)
sys.path.insert(0, os.path.dirname(testDir))
sys.path.insert(0, testDir)
alexandria = os.environ.get("ACT_ALEXANDRIA", shutil.which("alexandria"))
available  = haveOpenMM and alexandria is not None and haveData
if os.environ.get("ACT_REQUIRE_OPENMM") and not available:
    raise RuntimeError("OpenMM (%s), alexandria (%s) and the test data of ACT in ACT_TESTDATA (%s) "
                       "are required by ACT_REQUIRE_OPENMM" %
                       ( "found" if haveOpenMM else "not found", alexandria,
                         testData if haveData else "not found" ))

import openmm_compare as oc

referenceFile = os.path.join(testDir, "refdata", "openmm_regression.json")
update        = bool(os.environ.get("ACT_UPDATE_OPENMM_REFERENCE"))

# Van der Waals for both atom types of water, such that the combination
# rules are used
lj147 = oc.interaction("VANDERWAALS", "LJ14_7",
                       { "ho": { "sigma": ( 0.16, "nm" ), "epsilon": ( 0.1, "kJ/mol" ), "gamma": ( 0.10, "" ), "delta": ( 0.09, "" ) },
                         "o3": { "sigma": ( 0.36, "nm" ), "epsilon": ( 0.6, "kJ/mol" ), "gamma": ( 0.12, "" ), "delta": ( 0.07, "" ) } },
                       rules={ "sigma": "Volumetric", "epsilon": "Geometric", "gamma": "Arithmetic", "delta": "Arithmetic" },
                       options={ "nexcl": 2 })
wbh   = oc.interaction("VANDERWAALS", "WANG_BUCKINGHAM",
                       { "ho": { "sigma": ( 0.18, "nm" ), "epsilon": ( 0.1, "kJ/mol" ), "gamma": ( 11, "" ) },
                         "o3": { "sigma": ( 0.35, "nm" ), "epsilon": ( 0.7, "kJ/mol" ), "gamma": ( 13, "" ) } },
                       rules={ "sigma": "InverseSquare", "epsilon": "HogervorstEpsilon", "gamma": "MasonGamma" },
                       options={ "nexcl": 2 })
gaussian = oc.interaction("COULOMB", "COULOMB_GAUSSIAN",
                          { "ho_z": { "zeta": ( 14.0, "1/nm" ) }, "o3_z": { "zeta": ( 9.0, "1/nm" ) } },
                          options={ "epsilonr": "1.0", "nexcl": 2 })

# The force fields: a force field of the test data of ACT, the interactions
# of it that are replaced, the number of waters along an edge of the box,
# the cut-off in nm, and whether the shells are relaxed
forceFields = {
    "spce-native":    ( "SPCE", {}, 4, 0.6, False ),
    "lj147-point":    ( "SPCE", { "VANDERWAALS": lj147 }, 4, 0.6, False ),
    "wbh-gaussian":   ( "SPCE", { "VANDERWAALS": wbh, "COULOMB": gaussian }, 4, 0.6, False ),
    # Buckingham, Gaussian charges, shells and a virtual site
    "bk3":            ( "BK3", {}, 3, 0.45, True ),
    # The native force with shells and a virtual site
    "swm4-ndp":       ( "SWM4-NDP", {}, 3, 0.45, True ),
}
# The methods for the nonbonded interactions, with the dispersion correction or without
methods = [ ( "CutoffPeriodic", False ), ( "CutoffPeriodic", True ), ( "PME", False ), ( "PME", True ),
            ( "LJPME", False ) ]
# LJPME needs a sigma and an epsilon of each particle, which Buckingham has not
noLJPME = [ "bk3" ]

@unittest.skipUnless(available, "OpenMM, alexandria or the test data of ACT (ACT_TESTDATA) not available")
class PeriodicTestBase(unittest.TestCase):

    def setUp(self):
        self.workDir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.workDir, ignore_errors=True)

    def forceFieldFiles(self, name:str):
        """ \return the OpenMM force field file of a force field, made for one water molecule """
        base, interactions, _, _, _ = forceFields[name]
        ff    = os.path.join(self.workDir, name + ".xml")
        oc.editForceField(os.path.join(testData, "forcefields", base + ".xml"), ff, interactions)
        water = os.path.join(self.workDir, "water.pdb")
        oc.waterBox(water, n=1)
        xmlFile, _ = oc.openmmFiles(alexandria, ff, water, self.workDir, label=name)
        return xmlFile

    def energies(self, xmlFile:str, pdbFile:str, label:str, settings:str, relax:bool):
        """ \return the potential energy and the energy of each force """
        sim = oc.openmmSimulation(xmlFile, pdbFile, self.workDir, settings, label=label)
        try:
            if relax and sim.polarizable:
                sim.minimize_shells(5000)
            return oc.openmmEnergies(sim)
        finally:
            sim.txt.close()

class RegressionTest(PeriodicTestBase):
    """ Boxes of water compared with the reference values """

    def test_water_boxes(self):
        reference = {}
        if not update:
            with open(referenceFile) as inf:
                reference = json.load(inf)
        found = {}
        for name, ( _, _, n, cutoff, relax ) in forceFields.items():
            xmlFile = self.forceFieldFiles(name)
            pdbFile = os.path.join(self.workDir, name + "_box.pdb")
            oc.waterBox(pdbFile, n=n)
            for method, dispersion in methods:
                if method == "LJPME" and name in noLJPME:
                    continue
                case = "%s %s%s" % ( name, method, " dispersion" if dispersion else "" )
                with self.subTest(case=case):
                    settings = ( "nonbondedMethod = %s\nnonbondedCutoff = %g*nanometers\n"
                                 "useDispersionCorrection = %s\nuseOpenMMForce = False\n" %
                                 ( method, cutoff, str(dispersion) ) )
                    epot, forces = self.energies(xmlFile, pdbFile, case.replace(" ", "_"), settings, relax)
                    found[case]  = dict(forces, potential=epot)
                    if update:
                        continue
                    self.assertIn(case, reference, "No reference values, see the top of this file")
                    # Converged shells are not as precise as an energy
                    absolute = 2e-3 if relax else 2e-4
                    self.assertEqual(sorted(reference[case].keys()), sorted(found[case].keys()), case)
                    for force, expected in reference[case].items():
                        self.assertAlmostEqual(expected, found[case][force],
                                               delta=absolute + 1e-5*abs(expected),
                                               msg="%s: energy of %s" % ( case, force ))
        if update:
            os.makedirs(os.path.dirname(referenceFile), exist_ok=True)
            with open(referenceFile, "w") as outf:
                json.dump(found, outf, indent=1, sort_keys=True)
                outf.write("\n")
            self.skipTest("Reference values written to %s" % referenceFile)

class EwaldTest(PeriodicTestBase):
    """
    A water dimer in a box of 4 nm: the energy with PME is that without
    cut-off, but for the interaction with the periodic images, which is
    small for two molecules without a net charge. A wrong correction for
    the excluded pairs within a molecule gives hundreds of kJ/mol.
    """

    def test_dimer_in_box(self):
        box   = 4.0
        dimer = os.path.join(self.workDir, "dimer_box.pdb")
        with open(dimer, "w") as pdb:
            pdb.write("CRYST1%9.3f%9.3f%9.3f  90.00  90.00  90.00 P 1           1\n" % ( 10*box, 10*box, 10*box ))
            for i, ( name, resnr, x, y, z ) in enumerate(oc.waterDimer):
                pdb.write("ATOM  %5d %-4s HOH A%4d    %8.3f%8.3f%8.3f  1.00  0.00           %s\n" %
                          ( i+1, name, resnr, x + 5*box, y + 5*box, z + 5*box, name[0] ))
            pdb.write("END\n")
        for name, ( _, _, _, _, relax ) in forceFields.items():
            with self.subTest(forcefield=name):
                xmlFile  = self.forceFieldFiles(name)
                vacuum, _ = self.energies(xmlFile, dimer, name + "_vacuum",
                                          "nonbondedMethod = NoCutoff\nuseOpenMMForce = False\n", relax)
                # A cut-off beyond the size of the dimer, such that only
                # the electrostatics of the images differs
                pme, _    = self.energies(xmlFile, dimer, name + "_pme",
                                          "nonbondedMethod = PME\nnonbondedCutoff = 1.5*nanometers\n"
                                          "ewaldErrorTolerance = 1e-6\nuseOpenMMForce = False\n", relax)
                self.assertAlmostEqual(vacuum, pme, delta=0.1, msg=name)

if __name__ == "__main__":
    unittest.main()

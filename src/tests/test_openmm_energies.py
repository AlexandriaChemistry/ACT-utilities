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
The energy of a water dimer in ACT and in OpenMM, with the OpenMM force
field file of alexandria gentop and the interface in act_openmm.py, for
potentials and combination rules that went wrong before, see
https://github.com/AlexandriaChemistry/ACT/issues/1710 and
https://github.com/AlexandriaChemistry/ACT/issues/714

The force fields are made from SPCE.xml of the test data of ACT, which has
point charges that do not depend on the structure, with another Van der
Waals or bond potential. Both atom types have Van der Waals parameters,
such that the combination rules matter.

The tests are skipped if OpenMM cannot be imported, the alexandria program
cannot be found (PATH or ACT_ALEXANDRIA) or the test data of ACT cannot be
found (ACT_TESTDATA), unless ACT_REQUIRE_OPENMM is set, then they fail.
"""

import math, os, shutil, sys, tempfile, unittest
from types import SimpleNamespace

try:
    import openmm
    import openmm.unit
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

# Van der Waals parameters of the hydrogen (ho) and the oxygen (o3), with
# their units, and usual combination rules, for each potential
vdwParameters = {
    "LJ12_6": { "ho": { "sigma": ( 0.12, "nm" ),      "epsilon": ( 0.2, "kJ/mol" ) },
                "o3": { "sigma": ( 0.3165558, "nm" ), "epsilon": ( 0.65017032, "kJ/mol" ) } },
    "LJ8_6":  { "ho": { "sigma": ( 0.14, "nm" ),      "epsilon": ( 0.2, "kJ/mol" ) },
                "o3": { "sigma": ( 0.35, "nm" ),      "epsilon": ( 0.65, "kJ/mol" ) } },
    "BUCKINGHAM": { "ho": { "Abh": ( 10000, "kJ/mol" ),  "bbh": ( 40, "1/nm" ), "c6bh": ( 0.0002, "kJ/mol nm6" ) },
                    "o3": { "Abh": ( 200000, "kJ/mol" ), "bbh": ( 35, "1/nm" ), "c6bh": ( 0.003, "kJ/mol nm6" ) } },
    "SLATER_ISA_TT": { "ho": { "A": ( 10000, "kJ/mol" ), "bExch": ( 40, "1/nm" ), "bDisp": ( 38, "1/nm" ),
                               "c6": ( 0.0002, "kJ/mol nm6" ), "c8": ( 5e-6, "kJ/mol nm8" ),
                               "c10": ( 1e-7, "kJ/mol nm10" ) },
                       "o3": { "A": ( 200000, "kJ/mol" ), "bExch": ( 35, "1/nm" ), "bDisp": ( 33, "1/nm" ),
                               "c6": ( 0.003, "kJ/mol nm6" ), "c8": ( 1e-4, "kJ/mol nm8" ),
                               "c10": ( 3e-6, "kJ/mol nm10" ) } }
}
vdwRules = {
    "LJ12_6":        { "sigma": "Geometric", "epsilon": "Geometric" },
    "LJ8_6":         { "sigma": "Arithmetic", "epsilon": "Geometric" },
    "BUCKINGHAM":    { "Abh": "Geometric", "bbh": "Arithmetic", "c6bh": "Geometric" },
    "SLATER_ISA_TT": { "A": "Geometric", "bExch": "Arithmetic", "bDisp": "Arithmetic",
                       "c6": "Geometric", "c8": "Geometric", "c10": "Geometric" }
}

def vanDerWaals(function:str, rules:dict=None)->str:
    return oc.interaction("VANDERWAALS", function, vdwParameters[function],
                          rules=rules or vdwRules[function], options={ "nexcl": 2 })

@unittest.skipUnless(available, "OpenMM, alexandria or the test data of ACT (ACT_TESTDATA) not available")
class OpenMMEnergyTest(unittest.TestCase):

    def setUp(self):
        self.workDir = tempfile.mkdtemp()
        self.dimer   = os.path.join(self.workDir, "dimer.pdb")
        oc.writePdb(self.dimer, oc.waterDimer)

    def tearDown(self):
        shutil.rmtree(self.workDir, ignore_errors=True)

    def assertEnergy(self, expected:float, actual:float, msg:str):
        # ACT gives four decimals
        self.assertAlmostEqual(expected, actual, delta=2e-4 + 1e-6*abs(expected), msg=msg)

    def compare(self, interactions:dict, settings:str=""):
        """
        Compute the energy of the water dimer with SPC/E with the
        interactions replaced, in ACT and in OpenMM, and check that the
        potential energies are the same.
        \return the energy terms of ACT, the energies of the forces of
        OpenMM, and the simulation
        """
        ff = os.path.join(self.workDir, "ff.xml")
        oc.editForceField(spce, ff, interactions)
        act     = oc.actEnergies(alexandria, ff, self.dimer, self.workDir)
        xmlFile, pdbFile = oc.openmmFiles(alexandria, ff, self.dimer, self.workDir)
        sim     = oc.openmmSimulation(xmlFile, pdbFile, self.workDir, settings)
        epot, forces = oc.openmmEnergies(sim)
        self.assertEnergy(act["EPOT"], epot, "Potential energy, OpenMM forces %s" % str(forces))
        return act, forces, sim

    def checkVanDerWaals(self, function:str, rules:dict=None):
        """ Compare the Van der Waals energy of a potential as well """
        act, forces, sim = self.compare({ "VANDERWAALS": vanDerWaals(function, rules) })
        name = "VanderWaals" + function
        self.assertIn(name, forces, "No custom Van der Waals force: %s" % ", ".join(forces.keys()))
        self.assertEnergy(act["EXCHANGE"] + act["DISPERSION"], forces[name], function)
        # Not zero by accident
        self.assertGreater(abs(forces[name]), 0.1)
        sim.txt.close()
        return act, forces

    def test_lj12_6_geometric_sigma(self):
        """
        Lennard-Jones and point charges with a geometric sigma, which the
        native force of OpenMM does not have, issue 714
        """
        act, forces = self.checkVanDerWaals("LJ12_6")
        self.assertEnergy(act["COULOMB"], forces["CoulombPOINT"], "Coulomb")

    def test_lj12_6_combination_rules_matter(self):
        """ The rules of the test above differ from those of OpenMM """
        energy = {}
        for sigma in [ "Geometric", "Arithmetic" ]:
            ff = os.path.join(self.workDir, sigma + ".xml")
            oc.editForceField(spce, ff, { "VANDERWAALS": vanDerWaals("LJ12_6", { "sigma": sigma, "epsilon": "Geometric" }) })
            energy[sigma] = oc.actEnergies(alexandria, ff, self.dimer, self.workDir)["EPOT"]
        self.assertGreater(abs(energy["Geometric"] - energy["Arithmetic"]), 1.0)

    def test_lj12_6_native(self):
        """
        With the rules of OpenMM, arithmetic sigma and geometric epsilon,
        and point charges the native force of OpenMM is used
        """
        act, forces, sim = self.compare({ "VANDERWAALS": vanDerWaals("LJ12_6", { "sigma": "Arithmetic", "epsilon": "Geometric" }) })
        self.assertTrue(sim.useOpenMMForce)
        self.assertEqual([], [ name for name in forces if name.startswith("VanderWaals") ])
        sim.txt.close()

    def test_native_force_refused(self):
        """
        The native force cannot be asked for if the force field has other
        combination rules
        """
        with self.assertRaises(SystemExit) as refused:
            self.compare({ "VANDERWAALS": vanDerWaals("LJ12_6") }, "useOpenMMForce = True")
        self.assertIn("useOpenMMForce", str(refused.exception))

    def test_lj8_6(self):
        self.checkVanDerWaals("LJ8_6")

    def test_buckingham(self):
        self.checkVanDerWaals("BUCKINGHAM")

    def test_slater_isa_tt(self):
        self.checkVanDerWaals("SLATER_ISA_TT")

    def test_harmonic_bond_energy(self):
        """ The constant of a harmonic bond is part of the energy """
        bondenergy = -350.0
        bonds = oc.interaction("BONDS", "HARMONIC_BONDS",
                               { "h_b~o3_b": { "bondenergy": ( bondenergy, "kJ/mol" ),
                                               "bondlength": ( 100, "pm" ),
                                               "kb": ( 450000, "kJ/mol nm2" ) } })
        act, forces, sim = self.compare({ "BONDS": bonds })
        sim.txt.close()
        self.assertIn("HARMONIC_BONDS_ENERGY", forces)
        self.assertEnergy(4*bondenergy, forces["HARMONIC_BONDS_ENERGY"], "The constant of four bonds")
        self.assertEnergy(act["BONDS"], forces["HarmonicBondForce"] + forces["HARMONIC_BONDS_ENERGY"], "Bonds")

    def test_harmonic_bond_without_energy(self):
        """ No force for the constant if it is zero for all bonds """
        act, forces, sim = self.compare({})
        sim.txt.close()
        self.assertNotIn("HARMONIC_BONDS_ENERGY", forces)
        self.assertEnergy(act["BONDS"], forces["HarmonicBondForce"], "Bonds")

    def test_cubic_bonds(self):
        """
        The cubic bond potential, also beyond its maximum, where it is
        constant
        """
        bondlength, rmax, kb, De = 0.1, 0.16, 2.0e6, 400.0
        bonds = oc.interaction("BONDS", "CUBIC_BONDS",
                               { "h_b~o3_b": { "bondlength": ( 1000*bondlength, "pm" ),
                                               "rmax": ( 1000*rmax, "pm" ),
                                               "kb": ( kb, "kJ/mol nm3" ),
                                               "De": ( De, "kJ/mol" ) } })
        act, forces, sim = self.compare({ "BONDS": bonds })
        name = "CUBIC-BONDS"
        self.assertIn(name, forces)
        self.assertEnergy(act["BONDS"], forces[name], "Cubic bonds")

        def cubic(r:float)->float:
            # As the function of ACT, constant beyond the maximum
            r = min(r, ( 2*rmax + bondlength )/3)
            return kb*( r - bondlength )**2*( rmax - r ) - De

        # Move the first hydrogen to 0.25 nm from its oxygen, beyond rmax
        nm        = openmm.unit.nanometer
        positions = [ [ x.value_in_unit(nm) for x in pos ] for pos in sim.get_positions() ]
        atoms     = list(sim.topology.atoms())
        bonded    = [ ( b[0].index, b[1].index ) for b in sim.topology.bonds() ]
        self.assertEqual(4, len(bonded))
        i, j      = bonded[0]
        hydrogen, oxygen = ( i, j ) if atoms[i].element.symbol == "H" else ( j, i )
        vec       = [ positions[hydrogen][m] - positions[oxygen][m] for m in range(3) ]
        length    = math.sqrt(sum(v*v for v in vec))
        positions[hydrogen] = [ positions[oxygen][m] + 0.25*vec[m]/length for m in range(3) ]
        sim.set_positions(positions)
        expected  = 0.0
        for i, j in bonded:
            expected += cubic(math.sqrt(sum(( positions[i][m] - positions[j][m] )**2 for m in range(3))))
        _, forces = oc.openmmEnergies(sim)
        sim.txt.close()
        self.assertAlmostEqual(expected, forces[name], delta=1e-6*abs(expected))
        # The stretched bond is on the plateau
        self.assertAlmostEqual(cubic(0.25), 4*kb*( rmax - bondlength )**3/27 - De, delta=1e-9)

@unittest.skipUnless(haveOpenMM, "OpenMM not available")
class UnknownPotentialTest(unittest.TestCase):
    def test_unknown_potential_is_refused(self):
        """ A potential that the interface does not know is not left out """
        from act_openmm import ActOpenMMSim, CombinationRules
        force = openmm.CustomNonbondedForce("0")
        force.addGlobalParameter("pot-TANG_TOENNIES", 1)
        sim = SimpleNamespace(verbose=False, qdist="POINT", vdw="LJ12_6",
                              comb=CombinationRules("POINT", "LJ12_6"), nexcl=0, customnbs=[])
        with self.assertRaises(SystemExit) as refused:
            ActOpenMMSim.add_customnb(sim, force)
        self.assertIn("TANG_TOENNIES", str(refused.exception))
        self.assertEqual([], sim.customnbs)

@unittest.skipUnless(haveOpenMM, "OpenMM not available")
class FormatTest(unittest.TestCase):
    """
    The interface reads force field files with custom nonbonded forces of
    ACT only in its own format
    """

    def setUp(self):
        self.workDir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.workDir, ignore_errors=True)

    def write(self, info:str, custom:bool)->str:
        fileName = os.path.join(self.workDir, "ff.xml")
        with open(fileName, "w") as outf:
            outf.write('<ForceField>\n%s  <AtomTypes/>\n' % info)
            if custom:
                outf.write('  <CustomNonbondedForce energy="0" bondCutoff="0">\n'
                           '    <GlobalParameter name="pot-LJ14_7" defaultValue="1"/>\n'
                           '  </CustomNonbondedForce>\n')
            outf.write('  <NonbondedForce coulomb14scale="1" lj14scale="1"/>\n</ForceField>\n')
        return fileName

    @staticmethod
    def info(number)->str:
        return "  <Info>\n    <ActOpenMMFormat>%s</ActOpenMMFormat>\n  </Info>\n" % str(number)

    def test_format(self):
        from act_openmm import checkFormat, openMMFormat
        # The format of this interface, with and without custom forces
        checkFormat(self.write(self.info(openMMFormat), True))
        checkFormat(self.write(self.info(openMMFormat), False))
        # A file of an older alexandria, without a format: only if OpenMM
        # computes all forces itself
        checkFormat(self.write("", False))
        with self.assertRaises(SystemExit) as refused:
            checkFormat(self.write("", True))
        self.assertIn("alexandria gentop", str(refused.exception))
        # A file of a newer alexandria
        for custom in [ True, False ]:
            with self.assertRaises(SystemExit) as refused:
                checkFormat(self.write(self.info(openMMFormat + 1), custom))
            self.assertIn("update ACT-utilities", str(refused.exception))
        with self.assertRaises(SystemExit):
            checkFormat(self.write(self.info("two"), True))

if __name__ == "__main__":
    unittest.main()

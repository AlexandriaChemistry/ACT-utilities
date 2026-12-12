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
ACT and OpenMM compared for the potentials and the combination rules that
both support, with the OpenMM force field file of alexandria gentop and the
interface in act_openmm.py, see
https://github.com/AlexandriaChemistry/ACT/issues/1710

For each case
- the energy of a structure and its terms are the same in both programs,
- the energy that OpenMM computes at the minimum that ACT finds is that
  of ACT,
- both programs find the same minimum when they start from that structure:
  the same energy and the same coordinates. This is only checked if ACT
  computes in double precision, as OpenMM does in these tests.

The cases are force fields of the test data of ACT with compounds they
have parameters for, and force fields made from SPCE.xml of the test data,
which has point charges that do not depend on the structure, with one or
more interactions replaced. In the latter both atom types of water have Van
der Waals parameters, such that the combination rules matter in a water
dimer.

The tests are skipped if OpenMM cannot be imported, the alexandria program
cannot be found (PATH or ACT_ALEXANDRIA) or the test data of ACT cannot be
found (ACT_TESTDATA), unless ACT_REQUIRE_OPENMM is set, then they fail.
"""

import math, os, shutil, sys, tempfile, unittest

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

# Tolerances. ACT reports its energies with four decimals.
energyTolerance      = 2e-4   # kJ/mol, plus a part in a million
shellEnergyTolerance = 2e-3   # kJ/mol, with shells, which both programs relax
rmsdTolerance        = 1e-5   # nm
shellRmsdTolerance   = 1e-4   # nm
chargeTolerance      = 1e-6   # e

# Monomers of hydrogen fluoride from which the charges of each molecule of a
# dimer are generated, see oc.chargeArguments
hfMonomer  = os.path.join(testData, "molprop", "hf-hf.xml")

# Van der Waals parameters of the hydrogen (ho) and the oxygen (o3) of water
# for each potential, with their units
vdwParameters = {
    "LJ12_6": { "ho": { "sigma": ( 0.12, "nm" ),      "epsilon": ( 0.2, "kJ/mol" ) },
                "o3": { "sigma": ( 0.3165558, "nm" ), "epsilon": ( 0.65017032, "kJ/mol" ) } },
    "LJ8_6":  { "ho": { "sigma": ( 0.14, "nm" ),      "epsilon": ( 0.2, "kJ/mol" ) },
                "o3": { "sigma": ( 0.35, "nm" ),      "epsilon": ( 0.65, "kJ/mol" ) } },
    "LJ12_6_4": { "ho": { "sigma": ( 0.12, "nm" ),      "epsilon": ( 0.2, "kJ/mol" ),  "gamma": ( 0.0005, "kJ/mol nm4" ) },
                  "o3": { "sigma": ( 0.3165558, "nm" ), "epsilon": ( 0.65, "kJ/mol" ), "gamma": ( 0.002, "kJ/mol nm4" ) } },
    "LJ14_7": { "ho": { "sigma": ( 0.16, "nm" ), "epsilon": ( 0.1, "kJ/mol" ), "gamma": ( 0.10, "" ), "delta": ( 0.09, "" ) },
                "o3": { "sigma": ( 0.36, "nm" ), "epsilon": ( 0.6, "kJ/mol" ), "gamma": ( 0.12, "" ), "delta": ( 0.07, "" ) } },
    "WANG_BUCKINGHAM": { "ho": { "sigma": ( 0.18, "nm" ), "epsilon": ( 0.1, "kJ/mol" ), "gamma": ( 11, "" ) },
                         "o3": { "sigma": ( 0.35, "nm" ), "epsilon": ( 0.7, "kJ/mol" ), "gamma": ( 13, "" ) } },
    "GENERALIZED_BUCKINGHAM": { "ho": { "rmin": ( 0.18, "nm" ), "epsilon": ( 0.1, "kJ/mol" ), "gamma": ( 11, "" ), "delta": ( 3, "" ) },
                                "o3": { "rmin": ( 0.36, "nm" ), "epsilon": ( 0.6, "kJ/mol" ), "gamma": ( 13, "" ), "delta": ( 4, "" ) } },
    "BUCKINGHAM": { "ho": { "Abh": ( 10000, "kJ/mol" ),  "bbh": ( 40, "1/nm" ), "c6bh": ( 0.0002, "kJ/mol nm6" ) },
                    "o3": { "Abh": ( 200000, "kJ/mol" ), "bbh": ( 35, "1/nm" ), "c6bh": ( 0.003, "kJ/mol nm6" ) } },
    "TT2b": { "ho": { "Att2b": ( 10000, "kJ/mol" ), "bExchtt2b": ( 40, "1/nm" ), "bDisptt2b": ( 38, "1/nm" ),
                      "c6tt2b": ( 0.0002, "kJ/mol nm6" ), "c8tt2b": ( 5e-6, "kJ/mol nm8" ),
                      "c10tt2b": ( 1e-7, "kJ/mol nm10" ) },
              "o3": { "Att2b": ( 200000, "kJ/mol" ), "bExchtt2b": ( 35, "1/nm" ), "bDisptt2b": ( 33, "1/nm" ),
                      "c6tt2b": ( 0.003, "kJ/mol nm6" ), "c8tt2b": ( 1e-4, "kJ/mol nm8" ),
                      "c10tt2b": ( 3e-6, "kJ/mol nm10" ) } },
    "SLATER_ISA_TT": { "ho": { "A": ( 10000, "kJ/mol" ), "bExch": ( 40, "1/nm" ), "bDisp": ( 38, "1/nm" ),
                               "c6": ( 0.0002, "kJ/mol nm6" ), "c8": ( 5e-6, "kJ/mol nm8" ),
                               "c10": ( 1e-7, "kJ/mol nm10" ) },
                       "o3": { "A": ( 200000, "kJ/mol" ), "bExch": ( 35, "1/nm" ), "bDisp": ( 33, "1/nm" ),
                               "c6": ( 0.003, "kJ/mol nm6" ), "c8": ( 1e-4, "kJ/mol nm8" ),
                               "c10": ( 3e-6, "kJ/mol nm10" ) } }
}
# The usual combination rules of each potential
vdwRules = {
    "LJ12_6":   { "sigma": "Geometric", "epsilon": "Geometric" },
    "LJ8_6":    { "sigma": "Arithmetic", "epsilon": "Geometric" },
    "LJ12_6_4": { "sigma": "Geometric", "epsilon": "Geometric", "gamma": "Geometric" },
    "LJ14_7":   { "sigma": "Volumetric", "epsilon": "Geometric", "gamma": "Arithmetic", "delta": "Arithmetic" },
    "WANG_BUCKINGHAM": { "sigma": "Geometric", "epsilon": "Geometric", "gamma": "Geometric" },
    "GENERALIZED_BUCKINGHAM": { "rmin": "Geometric", "epsilon": "Geometric", "gamma": "Geometric", "delta": "Geometric" },
    "BUCKINGHAM":    { "Abh": "Geometric", "bbh": "Arithmetic", "c6bh": "Geometric" },
    "TT2b":          { "Att2b": "Geometric", "bExchtt2b": "Arithmetic", "bDisptt2b": "Arithmetic",
                       "c6tt2b": "Geometric", "c8tt2b": "Geometric", "c10tt2b": "Geometric" },
    "SLATER_ISA_TT": { "A": "Geometric", "bExch": "Arithmetic", "bDisp": "Arithmetic",
                       "c6": "Geometric", "c8": "Geometric", "c10": "Geometric" }
}

def vanDerWaals(function:str, rules:dict=None, parameters:dict=None, nexcl:int=2)->str:
    """ The Van der Waals interaction of a force field, with other rules or parameters if given """
    myrules = dict(vdwRules[function])
    myrules.update(rules or {})
    return oc.interaction("VANDERWAALS", function, parameters or vdwParameters[function],
                          rules=myrules, options={ "nexcl": nexcl })

def coulomb(function:str, zetaH:float, zetaO:float, nexcl:int=2, epsilonr:float=1.0)->str:
    """ The Coulomb interaction with the widths of the charges in 1/nm """
    return oc.interaction("COULOMB", function,
                          { "ho_z": { "zeta": ( zetaH, "1/nm" ) }, "o3_z": { "zeta": ( zetaO, "1/nm" ) } },
                          options={ "epsilonr": "%g" % epsilonr, "nexcl": nexcl })

def waterBonds(function:str, parameters:dict)->str:
    return oc.interaction("BONDS", function, { "h_b~o3_b": parameters })

def waterAngles(function:str, parameters:dict)->str:
    return oc.interaction("ANGLES", function, { "h_b~o3_b~h_b": parameters })

@unittest.skipUnless(available, "OpenMM, alexandria or the test data of ACT (ACT_TESTDATA) not available")
class CompareTestBase(unittest.TestCase):
    """ Runs the comparison of a force field and a structure """

    def setUp(self):
        self.workDir = tempfile.mkdtemp()
        self.dimer   = os.path.join(self.workDir, "dimer.pdb")
        oc.writePdb(self.dimer, oc.waterDimer)

    def tearDown(self):
        shutil.rmtree(self.workDir, ignore_errors=True)

    def check(self, label:str, ff:str, structure:str, minimize:bool=True, forces:list=None,
              charges:list=None, chargeScale:float=1.0, chargeFile:str=None)->dict:
        """
        Compare ACT and OpenMM for a force field file and a structure. The
        forces are names of forces of OpenMM, or the starts of names, that
        must be there with an energy that is not zero, to make sure that
        the potential of the test is used. The charges in OpenMM are those
        of ACT times chargeScale. The charges or the chargeFile with
        monomers are passed to alexandria, see oc.chargeArguments.
        """
        workDir = os.path.join(self.workDir, "".join(c if c.isalnum() else "_" for c in label))
        os.makedirs(workDir)
        result  = oc.compare(alexandria, ff, structure, workDir, charges=charges, minimize=minimize,
                             chargeScale=chargeScale, chargeFile=chargeFile)
        shells  = result["act"]["particles"] > len(result["act"]["atomCharges"])
        etol    = shellEnergyTolerance if shells else energyTolerance
        self.assertLess(result["chargeDifference"], chargeTolerance,
                        "%s: the charges of the atoms differ between ACT and OpenMM" % label)
        def same(pair, what):
            self.assertAlmostEqual(pair[0], pair[1], delta=etol + 1e-6*abs(pair[0]),
                                   msg="%s: %s, ACT and OpenMM. Forces of OpenMM: %s" %
                                   ( label, what, str(result["forces"]) ))
        same(result["single"], "potential energy")
        for term, pair in result["terms"].items():
            same(pair, term)
        for name in forces or []:
            found = [ energy for force, energy in result["forces"].items() if force.startswith(name) ]
            self.assertTrue(len(found) > 0 and any(abs(energy) > 1e-6 for energy in found),
                            "%s: no energy from a force %s in OpenMM: %s" % ( label, name, str(result["forces"]) ))
        if minimize:
            # Where ACT ends, the energy is the same in OpenMM
            same(result["atActMinimum"], "potential energy at the minimum of ACT")
            if result["act"]["doublePrecision"]:
                self.assertTrue(result["act"]["converged"], "%s: the minimization of ACT did not converge" % label)
                # The minimization did something
                self.assertLess(result["minimum"][0], result["single"][0] - 0.001, label)
                same(result["minimum"], "potential energy of the minimum")
                self.assertLess(result["rmsd"], shellRmsdTolerance if shells else rmsdTolerance,
                                "%s: the minima of ACT and OpenMM differ" % label)
            # In single precision the minimization of ACT does not always
            # converge, or ends in another minimum than that of OpenMM,
            # which computes in double precision here.
        return result

    def checkWater(self, label:str, interactions:dict, rows:dict=None, **kwargs)->dict:
        """
        A water dimer with SPC/E with the interactions replaced, and with
        the rows of the particle types hw and ow if given
        """
        ff = os.path.join(self.workDir, "".join(c if c.isalnum() else "_" for c in label) + ".xml")
        oc.editForceField(spce, ff, interactions, rows=rows)
        return self.check(label, ff, self.dimer, **kwargs)

class ForceFieldTest(CompareTestBase):
    """ Force fields of the test data of ACT """

    # The force field, the compound, whether to minimize, and forces of
    # OpenMM that the case is there for
    cases = [
        # Harmonic bonds and angles, periodic and improper dihedrals,
        # Lennard-Jones with Gaussian charges
        ( "ACS-g1", "acetone.sdf", True, [ "HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce",
                                           "CustomTorsionForce", "CoulombGAUSSIAN" ] ),
        ( "ACS-g1", "furan.sdf", True, [ "PeriodicTorsionForce" ] ),
        # A linear angle
        ( "ACS-g1", "acetonitrile.sdf", True, [ "LINEAR_ANGLES" ] ),
        # Two compounds with charges that ACT generates
        ( "ACS-g1", "methanol#water.pdb", True, [ "VanderWaalsLJ12_6" ] ),
        # Morse bonds, Fourier dihedrals, Wang-Buckingham, shells
        ( "ACS-pg1", "acetone.sdf", True, [ "MORSE-BONDS", "RBTorsionForce", "VanderWaalsWANG_BUCKINGHAM", "DrudeForce" ] ),
        # Generalized Buckingham
        ( "ACS-pg-gbham", "acetone.sdf", True, [ "VanderWaalsGENERALIZED_BUCKINGHAM" ] ),
        # Hua bonds
        ( "PC+GV-elec", "acetate.sdf", True, [ "HUA-BONDS" ] ),
        # Virtual sites on a bond, shells
        ( "ACS-pg-vs2", "water_dimer.pdb", True, [ "DrudeForce" ] ),
        # A virtual site at a fixed distance, buffered 14-7, bonds with a constant
        ( "ACS-v3fds", "water.sdf", True, [ "VanderWaalsLJ14_7", "HARMONIC_BONDS_ENERGY" ] ),
        # Virtual sites in and out of the plane of three atoms
        ( "ACS-pg-vs3", "water.sdf", True, [ "VanderWaalsGENERALIZED_BUCKINGHAM" ] ),
        # Water models: native force of OpenMM, with shells and virtual sites
        ( "SPCE", "water_dimer.pdb", True, [ "NonbondedForce" ] ),
        ( "TIP5P", "water_dimer.pdb", True, [ "NonbondedForce" ] ),
        ( "SWM4-NDP", "water_dimer.pdb", True, [ "NonbondedForce", "DrudeForce" ] ),
        # Buckingham, Gaussian charges, shells
        ( "BK3", "water_dimer.pdb", True, [ "VanderWaalsBUCKINGHAM", "DrudeForce" ] ),
        # Cross terms of bonds and angle, Morse bonds
        ( "TIP4P-Flex", "water_dimer.pdb", True, [ "CROSS_BOND_ANGLES", "MORSE-BONDS" ] ),
        # A virtual site on an ion and the fourth order term of the shells.
        # The minimum of this force field is not a physical one.
        ( "PG-pol-ions", "sodium#water.pdb", False, [ "HyperPolarisation" ] ),
    ]

    def test_force_fields(self):
        for ffName, compound, minimize, forces in self.cases:
            with self.subTest(forcefield=ffName, compound=compound):
                self.check("%s %s" % ( ffName, compound ),
                           os.path.join(testData, "forcefields", ffName + ".xml"),
                           os.path.join(testData, "molecules", compound),
                           minimize=minimize, forces=forces)

class VanDerWaalsTest(CompareTestBase):
    """ Each Van der Waals potential with its usual rules, for point and Gaussian charges """

    def test_potentials(self):
        for function in vdwParameters:
            for charge in [ "POINT", "GAUSSIAN" ]:
                with self.subTest(potential=function, charge=charge):
                    interactions = { "VANDERWAALS": vanDerWaals(function) }
                    if charge == "GAUSSIAN":
                        interactions["COULOMB"] = coulomb("COULOMB_GAUSSIAN", 14.0, 9.0)
                    self.checkWater("%s %s" % ( function, charge ), interactions,
                                    forces=[ "VanderWaals" + function, "Coulomb" + charge ])

class CombinationRuleTest(CompareTestBase):
    """ Each combination rule, for a parameter and a potential that can have it """

    # The potential, and the rules that differ from the usual ones
    cases = [
        ( "LJ12_6", { "sigma": "Volumetric" } ),
        ( "LJ12_6", { "sigma": "InverseSquare" } ),
        ( "LJ12_6", { "sigma": "WaldmanSigma" } ),
        ( "LJ12_6", { "sigma": "QiSigma" } ),
        ( "LJ12_6", { "sigma": "Yang" } ),
        ( "LJ12_6", { "sigma": ( "GeneralizedMean", 3.0 ) } ),
        ( "LJ12_6", { "sigma": ( "GeneralizedMean", -2.0 ) } ),
        ( "LJ12_6", { "sigma": ( "GeneralizedMean", 0.05 ) } ),
        # A small exponent, for which ACT writes a series without the power
        # 1/p, and zero, the geometric mean
        ( "LJ12_6", { "sigma": ( "GeneralizedMean", 0.005 ) } ),
        ( "LJ12_6", { "sigma": ( "GeneralizedMean", -0.005 ) } ),
        ( "LJ12_6", { "sigma": ( "GeneralizedMean", 0.0 ) } ),
        ( "LJ12_6", { "epsilon": "Arithmetic" } ),
        ( "LJ12_6", { "epsilon": "HogervorstEpsilon" } ),
        ( "LJ12_6", { "epsilon": "HalgrenEpsilon" } ),
        ( "LJ12_6", { "epsilon": "Yang" } ),
        ( "LJ12_6", { "epsilon": "WaldmanEpsilon", "sigma": "WaldmanSigma" } ),
        ( "LJ12_6", { "epsilon": "QiEpsilon", "sigma": "QiSigma" } ),
        ( "LJ12_6", { "epsilon": ( "GeneralizedMean", -1.0 ) } ),
        ( "LJ12_6", { "epsilon": ( "GeneralizedMean", 0.005 ) } ),
        ( "LJ12_6", { "epsilon": ( "GeneralizedMean", -0.3 ) } ),
        ( "LJ14_7", { "sigma": "Arithmetic", "epsilon": "HalgrenEpsilon" } ),
        ( "LJ14_7", { "epsilon": "WaldmanEpsilon", "sigma": "WaldmanSigma" } ),
        ( "WANG_BUCKINGHAM", { "sigma": "HogervorstSigma", "epsilon": "HogervorstEpsilon", "gamma": "Arithmetic" } ),
        # The sigma of Hogervorst with other rules for epsilon and gamma
        ( "WANG_BUCKINGHAM", { "sigma": "HogervorstSigma" } ),
        ( "GENERALIZED_BUCKINGHAM", { "rmin": "HogervorstSigma" } ),
        ( "WANG_BUCKINGHAM", { "sigma": "InverseSquare", "epsilon": "HogervorstEpsilon", "gamma": "MasonGamma" } ),
        ( "GENERALIZED_BUCKINGHAM", { "rmin": "HogervorstSigma", "epsilon": "HogervorstEpsilon", "gamma": "Arithmetic" } ),
        ( "BUCKINGHAM", { "Abh": "Arithmetic", "bbh": "Geometric", "c6bh": "Arithmetic" } ),
    ]

    @staticmethod
    def name(function:str, rules:dict)->str:
        return function + " " + " ".join("%s %s" % ( param, rule if isinstance(rule, str) else "%s %g" % rule )
                                         for param, rule in sorted(rules.items()))

    def test_rules(self):
        for function, rules in self.cases:
            with self.subTest(potential=function, rules=rules):
                self.checkWater(self.name(function, rules), { "VANDERWAALS": vanDerWaals(function, rules) },
                                forces=[ "VanderWaals" + function ])

    def test_rules_with_a_particle_without_parameters(self):
        """
        The hydrogen has no Van der Waals interaction, its parameters are
        zero: no rule may divide by zero. Only the energy of the structure
        is compared, without Van der Waals on the hydrogen there is not
        always a minimum.
        """
        for function, rules in self.cases:
            with self.subTest(potential=function, rules=rules):
                # ACT wants a gamma above 6 for the sigma of Hogervorst
                keep       = [ "gamma" ] if "HogervorstSigma" in rules.values() else []
                parameters = { "o3": vdwParameters[function]["o3"],
                               "ho": { param: ( value if param in keep else 0.0, unit )
                                       for param, ( value, unit ) in vdwParameters[function]["ho"].items() } }
                self.checkWater(self.name(function, rules) + " zero",
                                { "VANDERWAALS": vanDerWaals(function, rules, parameters) },
                                minimize=False, forces=[ "VanderWaals" + function ])

class ChargeTest(CompareTestBase):
    """ The charge distributions """

    def test_gaussian_widths(self):
        """ Two different widths, and a Gaussian charge with a point charge """
        for zetaH, zetaO in [ ( 14.0, 9.0 ), ( 5.0, 22.0 ), ( 0.0, 11.0 ), ( 12.0, 0.0 ) ]:
            with self.subTest(zetaH=zetaH, zetaO=zetaO):
                self.checkWater("gaussian %g %g" % ( zetaH, zetaO ),
                                { "VANDERWAALS": vanDerWaals("LJ12_6"),
                                  "COULOMB": coulomb("COULOMB_GAUSSIAN", zetaH, zetaO) },
                                forces=[ "CoulombGAUSSIAN" ])

    # Slater charges are supported in OpenMM for the first row only, hence
    # the oxygen of these tests is of the first row
    firstRow = { "hw": 1, "ow": 1 }

    def test_slater_widths(self):
        """
        Slater charges of the first row: widths that differ a factor of
        two or more, less than that, very little and not at all, widths
        for which the series for short distances is used, and a Slater
        charge with a point charge.
        """
        for zetaH, zetaO in [ ( 14.0, 9.0 ), ( 5.0, 22.0 ), ( 11.0, 11.0 ), ( 12.0, 12.000001 ), ( 20.0, 20.01 ),
                              ( 5.0, 5.0 ), ( 4.0, 6.0 ), ( 3.0, 7.5 ), ( 0.0, 11.0 ), ( 12.0, 0.0 ) ]:
            with self.subTest(zetaH=zetaH, zetaO=zetaO):
                self.checkWater("slater %g %g" % ( zetaH, zetaO ),
                                { "VANDERWAALS": vanDerWaals("LJ12_6"),
                                  "COULOMB": coulomb("COULOMB_SLATER", zetaH, zetaO) },
                                rows=self.firstRow, forces=[ "CoulombSLATER" ])

    def test_slater_force_field(self):
        """
        Hydrogen fluoride in ACS-ps: Slater charges of the first row on
        the atoms, the shells and the virtual site on the bond. The
        charges that ACT generates depend on the structure, and an OpenMM
        force field file has one set of charges for a compound, hence the
        charges are generated from the monomer in a molprop file, for
        both molecules in both programs.
        """
        self.check("ACS-ps hydrogen fluoride", os.path.join(testData, "forcefields", "ACS-ps.xml"),
                   os.path.join(testData, "molecules", "hydrogen-fluoride#hydrogen-fluoride.pdb"),
                   chargeFile=hfMonomer, forces=[ "CoulombSLATER", "DrudeForce" ])
        # In a molecule a shell has the row of its atom. The shell of
        # helium has the width and minus the charge of its atom, and a
        # particle type of row zero. Were it a point charge for that
        # reason, two helium atoms would have a Coulomb energy.
        result = self.check("ACS-ps helium", os.path.join(testData, "forcefields", "ACS-ps.xml"),
                            os.path.join(testData, "molecules", "helium#helium.pdb"), minimize=False)
        self.assertLess(abs(result["forces"]["CoulombSLATER"]), 1e-6)

    def test_slater_rows(self):
        """
        A Slater charge of row zero is a point charge, whatever its width,
        and charges beyond the first row are not written.
        """
        energy = {}
        for label, function, rows in [ ( "point", "COULOMB_POINT", {} ),
                                       ( "slater", "COULOMB_SLATER", self.firstRow ),
                                       ( "slater h0", "COULOMB_SLATER", { "hw": 0, "ow": 1 } ),
                                       ( "slater o0", "COULOMB_SLATER", { "hw": 1, "ow": 0 } ),
                                       ( "slater h0 o0", "COULOMB_SLATER", { "hw": 0, "ow": 0 } ) ]:
            with self.subTest(label=label):
                # Point charges have no width in the force field
                zeta   = ( 0.0, 0.0 ) if function == "COULOMB_POINT" else ( 14.0, 9.0 )
                result = self.checkWater(label, { "VANDERWAALS": vanDerWaals("LJ12_6"),
                                                  "COULOMB": coulomb(function, zeta[0], zeta[1]) },
                                         rows=rows, minimize=False)
                energy[label] = result["single"][1]
        # The rows matter, and two charges of row zero are point charges
        self.assertEqual(4, len(set(round(energy[label], 3) for label in energy if label != "slater h0 o0")),
                         str(energy))
        self.assertAlmostEqual(energy["point"], energy["slater h0 o0"], delta=1e-6)
        with self.assertRaisesRegex(RuntimeError, "Slater charges of row 2 are not supported for OpenMM"):
            self.checkWater("slater second row", { "VANDERWAALS": vanDerWaals("LJ12_6"),
                                                   "COULOMB": coulomb("COULOMB_SLATER", 14.0, 9.0) },
                            minimize=False)

    def test_slater_single_precision(self):
        """
        Most platforms of OpenMM compute in single precision. The energy
        expression for Slater charges should then be as good as it is in
        double precision, also for widths that are close to each other and
        at short distances, where the formulas of the Coulomb integrals
        lose all their digits.
        """
        import xml.etree.ElementTree as ET
        try:
            platform = openmm.Platform.getPlatformByName("CPU")
        except Exception:
            self.skipTest("No CPU platform in OpenMM")
        ff = os.path.join(self.workDir, "slater.xml")
        oc.editForceField(spce, ff, { "VANDERWAALS": vanDerWaals("LJ12_6"),
                                      "COULOMB": coulomb("COULOMB_SLATER", 14.0, 9.0) }, rows=self.firstRow)
        xmlFile, _ = oc.openmmFiles(alexandria, ff, self.dimer, self.workDir, label="slater")
        expression = None
        for node in ET.parse(xmlFile).getroot().iter("CustomNonbondedForce"):
            if any(par.get("name") == "pot-COULOMB_SLATER" for par in node.iter("GlobalParameter")):
                expression = node.get("energy")
        self.assertIsNotNone(expression, "No force for Slater charges in " + xmlFile)
        # The expression starts with the electric conversion factor
        coulombFactor = float(expression.split("*")[0])
        self.assertAlmostEqual(138.935458, coulombFactor, delta=1e-5)

        def context(platform):
            system = openmm.System()
            force  = openmm.CustomNonbondedForce(expression)
            for name in [ "act_ewald_alpha", "act_rf_shift" ]:
                force.addGlobalParameter(name, 0.0)
            for name in [ "charge", "zeta" ]:
                force.addPerParticleParameter(name)
            for i in range(2):
                system.addParticle(1.0)
                force.addParticle([ 1.0, 1.0 ])
            force.setNonbondedMethod(openmm.CustomNonbondedForce.NoCutoff)
            system.addForce(force)
            return force, openmm.Context(system, openmm.VerletIntegrator(0.001), platform)

        def energyAndForce(force, context, r:float, zi:float, zj:float):
            force.setParticleParameters(0, [ 1.0, zi ])
            force.setParticleParameters(1, [ 1.0, zj ])
            force.updateParametersInContext(context)
            context.setPositions([ openmm.Vec3(0, 0, 0), openmm.Vec3(r, 0, 0) ])
            state = context.getState(getEnergy=True, getForces=True)
            return ( state.getPotentialEnergy().value_in_unit(openmm.unit.kilojoule_per_mole),
                     state.getForces()[1][0].value_in_unit(openmm.unit.kilojoule_per_mole/openmm.unit.nanometer) )

        single    = context(platform)
        reference = context(openmm.Platform.getPlatformByName("Reference"))
        count     = 0
        for zi, zj in [ ( 15.0, 15.0 ), ( 12.0, 12.000001 ), ( 20.0, 20.01 ), ( 20.0, 20.4 ), ( 18.0, 22.0 ),
                        ( 30.0, 15.5 ), ( 30.0, 14.5 ), ( 40.0, 9.0 ), ( 300.0, 2.0 ), ( 0.0, 11.0 ), ( 40.0, 0.0 ),
                        ( 0.0, 0.0 ) ]:
            for s in [ 0.05, 0.4, 0.76, 1.49, 1.51, 1.99, 2.01, 3.0, 4.01, 7.0, 25.0, 60.0, 400.0 ]:
                r      = s/( zi + zj if zi + zj > 0 else 20.0 )
                eS, fS = energyAndForce(single[0], single[1], r, zi, zj)
                eD, fD = energyAndForce(reference[0], reference[1], r, zi, zj)
                with self.subTest(zi=zi, zj=zj, r=r):
                    self.assertTrue(math.isfinite(eS) and math.isfinite(fS))
                    self.assertAlmostEqual(eD, eS, delta=2e-6*abs(eD))
                    # At short distances the force goes to zero, the energy
                    # over the distance is the measure there
                    self.assertAlmostEqual(fD, fS, delta=2e-6*max(abs(fD), abs(eD)/r))
                    if zi == zj and zi > 0:
                        # The integral for equal widths
                        a = zi*r
                        self.assertAlmostEqual(coulombFactor*( 1 - math.exp(-2*a)*( 24 + 33*a + 18*a*a + 4*a**3 )/24 )/r,
                                               eD, delta=1e-9*abs(eD))
                    elif zi + zj == 0:
                        self.assertAlmostEqual(coulombFactor/r, eD, delta=1e-12*abs(eD))
                count += 1
        self.assertEqual(12*13, count)

    def test_relative_dielectric_constant(self):
        """ A relative dielectric constant that is not one scales the charges """
        for charge, zeta in [ ( "POINT", ( 0.0, 0.0 ) ), ( "GAUSSIAN", ( 14.0, 9.0 ) ) ]:
            with self.subTest(charge=charge):
                reference = self.checkWater("epsilonr 1 %s" % charge,
                                            { "VANDERWAALS": vanDerWaals("LJ12_6"),
                                              "COULOMB": coulomb("COULOMB_" + charge, zeta[0], zeta[1]) })
                # The charges in the file for OpenMM include the constant
                scaled    = self.checkWater("epsilonr 2 %s" % charge,
                                            { "VANDERWAALS": vanDerWaals("LJ12_6"),
                                              "COULOMB": coulomb("COULOMB_" + charge, zeta[0], zeta[1], epsilonr=2.0) },
                                            forces=[ "Coulomb" + charge ], chargeScale=math.sqrt(0.5))
                self.assertAlmostEqual(0.5*reference["forces"]["Coulomb" + charge],
                                       scaled["forces"]["Coulomb" + charge], delta=1e-6)

class InductionCorrectionTest(CompareTestBase):
    """
    The correction of the induction of MacDaniel and Schmidt, with
    polarizable water of the force field ACS-pol of the test data, which
    has the correction but no values for it or for Van der Waals
    """

    def test_macdaniel_schmidt(self):
        atoms  = [ "c2", "c3", "h1", "ha", "hc", "hn", "ho", "hw", "n2", "o3", "ow" ]
        shells = [ "c2_s", "c3_s", "n2_s", "o3_s", "ow_s" ]
        heavy  = lambda atom: atom[0] != "h"
        vdw    = { atom: { "sigma":   ( 0.33 if heavy(atom) else 0.18, "nm" ),
                           "epsilon": ( 0.7 if heavy(atom) else 0.1, "kJ/mol" ),
                           "gamma":   ( 13 if heavy(atom) else 11, "" ) } for atom in atoms }
        vdw.update({ shell: { "sigma": ( 0.0, "nm" ), "epsilon": ( 0.0, "kJ/mol" ), "gamma": ( 1, "" ) }
                     for shell in shells })
        induction = { atom: { "a1dexp": ( 4000.0 if heavy(atom) else 300.0, "kJ/mol" ),
                              "a2dexp": ( 9000.0 if heavy(atom) else 900.0, "kJ/mol" ),
                              "bdexp":  ( 28.0 if heavy(atom) else 33.0, "1/nm" ) } for atom in atoms }
        # The shells take part in the correction too
        induction.update({ shell: { "a1dexp": ( 1500.0, "kJ/mol" ), "a2dexp": ( 3000.0, "kJ/mol" ),
                                    "bdexp": ( 25.0, "1/nm" ) } for shell in shells })
        ff = os.path.join(self.workDir, "induction.xml")
        oc.editForceField(os.path.join(testData, "forcefields", "ACS-pol.xml"), ff, {
            "VANDERWAALS": oc.interaction("VANDERWAALS", "WANG_BUCKINGHAM", vdw, options={ "nexcl": 2 },
                                          rules={ "sigma": "InverseSquare", "epsilon": "HogervorstEpsilon",
                                                  "gamma": "MasonGamma" }),
            "INDUCTIONCORRECTION": oc.interaction("INDUCTIONCORRECTION", "MACDANIEL_SCHMIDT", induction,
                                                  options={ "nexcl": 2 },
                                                  rules={ "a1dexp": "Geometric", "a2dexp": "Geometric",
                                                          "bdexp": "Arithmetic" }) })
        self.check("induction correction", ff, os.path.join(testData, "molecules", "water_dimer.pdb"),
                   forces=[ "MACDANIEL_SCHMIDT", "VanderWaalsWANG_BUCKINGHAM", "DrudeForce" ])

class VanDerWaalsCorrectionTest(CompareTestBase):
    """
    The Born-Mayer correction of Van der Waals with the Kronecker
    combination rule: only between a virtual site and an atom. With
    hydrogen fluoride with virtual sites of the force field HF-LJ14-7 of
    the test data, to which the correction is added.
    """

    def test_born_mayer_kronecker(self):
        source    = os.path.join(testData, "forcefields", "HF-LJ14-7.xml")
        structure = os.path.join(testData, "molecules", "hydrogen-fluoride#hydrogen-fluoride.pdb")
        # Not zero for the atoms either, such that a pair of atoms or of
        # virtual sites would count if the rule were another one
        correction = oc.interaction("VDWCORRECTION", "BORN_MAYER",
                                    { "f":    { "aexp": ( 9000.0, "kJ/mol" ),  "bexp": ( 30.0, "1/nm" ) },
                                      "hf":   { "aexp": ( 2000.0, "kJ/mol" ),  "bexp": ( 35.0, "1/nm" ) },
                                      "v2f1": { "aexp": ( 60000.0, "kJ/mol" ), "bexp": ( 28.0, "1/nm" ) },
                                      "v2f2": { "aexp": ( 20000.0, "kJ/mol" ), "bexp": ( 33.0, "1/nm" ) } },
                                    rules={ "aexp": "Kronecker", "bexp": "Arithmetic" }, options={ "nexcl": 2 })
        ff = os.path.join(self.workDir, "bornmayer.xml")
        oc.editForceField(source, ff, {}, added=[ correction ])
        # The two molecules of this dimer do not have the same bond length,
        # and the charges of this force field depend on the structure. They
        # are generated from the monomer in a molprop file, such that both
        # molecules have the same charges in ACT, as in OpenMM.
        reference = self.check("HF-LJ14-7", source, structure, minimize=False, chargeFile=hfMonomer)
        result    = self.check("HF-LJ14-7 Born-Mayer", ff, structure, minimize=False, chargeFile=hfMonomer,
                               forces=[ "BORN_MAYER" ])
        self.assertNotIn("BORN_MAYER", reference["forces"])
        bornMayer = result["forces"]["BORN_MAYER"]
        self.assertGreater(abs(bornMayer), 1.0)
        # The rest is as without the correction, in both programs. ACT
        # reports its energies with four decimals.
        for k, delta in enumerate([ 5e-4, 1e-6 ]):
            self.assertAlmostEqual(reference["single"][k], result["single"][k] - bornMayer, delta=delta)

class VirtualSiteTest(CompareTestBase):
    """
    The virtual sites that are local coordinate sites in OpenMM, see
    https://github.com/AlexandriaChemistry/ACT/issues/1724
    Each site has a charge that interacts with another molecule or with
    atoms that are not excluded, such that a site at the wrong place
    changes the energy, and the minimization moves the molecules away
    from the structure in the file.
    """

    def amineForceField(self, label:str, siteCharge:float)->str:
        """
        ACS-pg-vs3, which has the four particle sites of amines, with bonds,
        angles and a dihedral for ammonia and methylamine, which it does not
        have, and a charge on the sites
        \return the name of the force field file
        """
        morse = lambda b0, De: { "D0": ( 0.0, "kJ/mol" ), "De": ( De, "kJ/mol" ), "beta": ( 20.0, "1/nm" ),
                                 "bondlength": ( b0, "pm" ) }
        harm  = lambda theta: { "angle": ( theta, "degree" ), "kt": ( 300.0, "kJ/mol/rad2" ) }
        bonds = oc.interaction("BONDS", "MORSE_BONDS",
                               { "h_b~o3_b": morse(97.4, 400), "h_b~n3_b": morse(101.5, 420),
                                 "c3_b~n3_b": morse(146.5, 350), "c3_b~h_b": morse(109.2, 410) })
        angles = oc.interaction("ANGLES", "HARMONIC_ANGLES",
                                { "h_b~o3_b~h_b": harm(106.6), "h_b~n3_b~h_b": harm(106.0),
                                  "c3_b~n3_b~h_b": harm(110.0), "h_b~c3_b~n3_b": harm(110.5),
                                  "h_b~c3_b~h_b": harm(108.5) })
        fourier = { "c%d" % k: ( c, "kJ/mol" ) for k, c in enumerate([ 0.3, 0.0, 0.0, -0.3, 0.0, 0.0 ]) }
        dihedrals = oc.interaction("PROPER_DIHEDRALS", "FOURIER_DIHEDRALS", { "h_b~c3_b~n3_b~h_b": fourier })
        ff = os.path.join(self.workDir, label + ".xml")
        oc.editForceField(os.path.join(testData, "forcefields", "ACS-pg-vs3.xml"), ff,
                          { "BONDS": bonds, "ANGLES": angles, "PROPER_DIHEDRALS": dihedrals },
                          charges={ "v4": siteCharge })
        return ff

    def checkDimer(self, label:str, ff:str, atoms:list, resname:str,
                   place:tuple=( 0.5, 0.2, 3.6 ), **kwargs)->dict:
        """
        Compare ACT and OpenMM for a dimer of the molecule with the atoms,
        tuples of the name and the coordinates in Angstrom with three
        decimals as in a PDB file, the second molecule turned over and
        moved: its atom at x, y, z goes to x + dx, y + dy, z0 - z in Angstrom,
        with place = ( dx, dy, z0 ). The place has to be well inside the
        basin of one minimum, such that both programs find the same one, also
        with the rounding of another platform. Since all atoms of a small molecule are excluded from its
        sites, only another molecule sees where they are. ACT generates
        the charges of the two molecules with each other present, hence
        they differ, whereas OpenMM has those of the first molecule for
        both. Both programs get the charges of all particles of the
        monomer for both molecules instead.
        """
        monomer = os.path.join(self.workDir, label + "_monomer.pdb")
        oc.writePdb(monomer, [ ( name, 1, x, y, z ) for name, x, y, z in atoms ], resname=resname)
        monomerDir = os.path.join(self.workDir, label + "_monomer")
        os.makedirs(monomerDir)
        charges = oc.actMinimize(alexandria, ff, monomer, monomerDir)["charges"]
        dimer   = os.path.join(self.workDir, label + "_dimer.pdb")
        dx, dy, z0 = place
        oc.writePdb(dimer, ( [ ( name, 1, x, y, z ) for name, x, y, z in atoms ] +
                             [ ( name, 2, x + dx, y + dy, z0 - z ) for name, x, y, z in atoms ] ),
                    resname=resname)
        return self.check(label, ff, dimer, charges=2*charges, **kwargs)

    def test_vsite2fd(self):
        """ A site at a fixed distance along the bond of hydrogen fluoride, with a charge """
        self.check("VSITE2FD", os.path.join(testData, "forcefields", "HF-vsite2fd.xml"),
                   os.path.join(testData, "molecules", "hydrogen-fluoride#hydrogen-fluoride.pdb"))

    def test_vsite3fad(self):
        """
        Two sites at a fixed distance and angle on each water of a dimer,
        with a charge. The charges of the force field depend on the
        structure, hence they are generated from a monomer, see
        https://github.com/AlexandriaChemistry/ACT/issues/1721
        """
        ff = os.path.join(self.workDir, "vsite3fad.xml")
        oc.editForceField(os.path.join(testData, "forcefields", "ACS-v3fad.xml"), ff, {},
                          charges={ "v3Ow": 0.2 })
        self.check("VSITE3FAD", ff, os.path.join(testData, "molecules", "water_dimer.pdb"),
                   chargeFile=os.path.join(testData, "molprop", "water-forces.xml"))

    def test_vsite4_vsite4s(self):
        """ The VSITE4 and VSITE4S sites of the amine of methylamine, with a charge, in a dimer """
        # methylamine.sdf of the test data
        methylamine = [ ( "N",   0.000,  0.000,  0.000 ), ( "C",   1.470,  0.000,  0.000 ),
                        ( "H1", -0.342,  0.814,  0.470 ), ( "H2", -0.342, -0.814,  0.470 ),
                        ( "H3",  1.836,  0.000, -1.028 ), ( "H4",  1.836,  0.890,  0.514 ),
                        ( "H5",  1.836, -0.890,  0.514 ) ]
        # From the place of the ammonia test the minimization of OpenMM
        # ended in another minimum on Linux, it starts on the ridge between
        # two minima. From this one starts moved by up to 0.001 nm all end
        # in the minimum of ACT.
        self.checkDimer("VSITE4 VSITE4S", self.amineForceField("vsite4", 0.4), methylamine, "MAM",
                        place=( 1.0, -0.4, 3.8 ), forces=[ "DrudeForce" ])

    def test_vsite4s3(self):
        """ The VSITE4S3 site of ammonia, with a charge, in a dimer """
        # ammonia.sdf of the test data, rounded
        ammonia = [ ( "H1", -0.217,  0.916, -0.262 ), ( "N",   0.000,  0.000,  0.112 ),
                    ( "H2", -0.686, -0.646, -0.262 ), ( "H3",  0.902, -0.271, -0.262 ) ]
        self.checkDimer("VSITE4S3", self.amineForceField("vsite4s3", 0.4), ammonia, "NH3",
                        forces=[ "DrudeForce" ])

class BondedTest(CompareTestBase):
    """ The bond and angle potentials, on water """

    def test_bonds(self):
        cases = {
            "HARMONIC_BONDS": { "bondenergy": ( -350.0, "kJ/mol" ), "bondlength": ( 100, "pm" ),
                                "kb": ( 450000, "kJ/mol nm2" ) },
            "MORSE_BONDS":    { "beta": ( 23.0, "1/nm" ), "De": ( 420.0, "kJ/mol" ), "D0": ( -15.0, "kJ/mol" ),
                                "bondlength": ( 98, "pm" ) },
            "HUA_BONDS":      { "De": ( 420.0, "kJ/mol" ), "b": ( 23.0, "1/nm" ), "bondlength": ( 98, "pm" ),
                                "c": ( 0.05, "" ) },
            "CUBIC_BONDS":    { "bondlength": ( 100, "pm" ), "rmax": ( 200, "pm" ), "kb": ( 2.0e6, "kJ/mol nm3" ),
                                "De": ( 400.0, "kJ/mol" ) },
            "QUARTIC_BONDS":  { "bondlength": ( 98, "pm" ), "cb0": ( -12.0, "kJ/mol" ), "cb1": ( 0.0, "kJ/mol/nm" ),
                                "cb2": ( 220000.0, "kJ/mol/nm2" ), "cb3": ( -5.0e6, "kJ/mol/nm3" ),
                                "cb4": ( 7.0e7, "kJ/mol/nm4" ) },
        }
        names = { "HARMONIC_BONDS": "HARMONIC_BONDS_ENERGY", "MORSE_BONDS": "MORSE-BONDS", "HUA_BONDS": "HUA-BONDS",
                  "CUBIC_BONDS": "CUBIC-BONDS", "QUARTIC_BONDS": "QUARTIC-BONDS" }
        for function, parameters in cases.items():
            with self.subTest(bonds=function):
                self.checkWater(function, { "BONDS": waterBonds(function, parameters) }, forces=[ names[function] ])

    def test_angles(self):
        cases = {
            "QUARTIC_ANGLES": { "angle": ( 104.5, "degree" ), "ct0": ( 3.0, "kJ/mol" ), "ct1": ( 0.0, "kJ/mol/rad" ),
                                "ct2": ( 190.0, "kJ/mol/rad2" ), "ct3": ( -60.0, "kJ/mol/rad3" ),
                                "ct4": ( 40.0, "kJ/mol/rad4" ) },
            "UREY_BRADLEY_ANGLES": { "kt": ( 300.0, "kJ/mol/rad2" ), "ub_angle": ( 104.5, "degree" ),
                                     "r13": ( 158, "pm" ), "kub": ( 30000.0, "kJ/mol nm2" ) },
        }
        names = { "QUARTIC_ANGLES": "CustomAngleForce", "UREY_BRADLEY_ANGLES": "UREY_BRADLEY_ANGLES" }
        for function, parameters in cases.items():
            with self.subTest(angles=function):
                self.checkWater(function, { "ANGLES": waterAngles(function, parameters) }, forces=[ names[function] ])

class ExclusionTest(CompareTestBase):
    """ The number of bonds over which nonbonded interactions are excluded """

    def test_exclusions(self):
        energies = {}
        for nexcl in [ 0, 1, 2 ]:
            for charge in [ "POINT", "GAUSSIAN", "SLATER" ]:
                with self.subTest(nexcl=nexcl, charge=charge):
                    zeta   = ( 0.0, 0.0 ) if charge == "POINT" else ( 14.0, 9.0 )
                    # Without exclusions the atoms of a bond attract each
                    # other, there is no minimum to compare for all cases
                    result = self.checkWater("nexcl %d %s" % ( nexcl, charge ),
                                             { "VANDERWAALS": vanDerWaals("LJ12_6", nexcl=nexcl),
                                               "COULOMB": coulomb("COULOMB_" + charge, zeta[0], zeta[1], nexcl=nexcl) },
                                             # Slater charges of the first row only
                                             rows={ "hw": 1, "ow": 1 } if charge == "SLATER" else None,
                                             minimize=nexcl > 0)
                    energies[( nexcl, charge )] = result["single"][0]
        # The exclusions matter
        for charge in [ "POINT", "GAUSSIAN", "SLATER" ]:
            self.assertEqual(3, len(set(round(energies[( nexcl, charge )], 3) for nexcl in [ 0, 1, 2 ])), charge)

if __name__ == "__main__":
    unittest.main()

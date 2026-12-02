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
- LJPME with the custom forces of the interface is compared with the
  NonbondedForce of OpenMM for Lennard-Jones, and its parts are compared
  with sums over the pairs of particles for the other potentials, see
  https://github.com/AlexandriaChemistry/ACT/issues/1717

The tests are skipped if OpenMM cannot be imported, the alexandria program
cannot be found (PATH or ACT_ALEXANDRIA) or the test data of ACT cannot be
found (ACT_TESTDATA), unless ACT_REQUIRE_OPENMM is set, then they fail.
"""

import json, math, os, shutil, sys, tempfile, unittest
from unittest import mock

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

# Van der Waals parameters of the hydrogen (ho) and the oxygen (o3) of water
# for LJPME, with combination rules that make the dispersion coefficient
# of a pair the geometric mean of those of the particles, as LJPME does
ljpmeModels = {
    "LJ12_6": ( { "ho": { "sigma": ( 0.12, "nm" ), "epsilon": ( 0.2, "kJ/mol" ) },
                  "o3": { "sigma": ( 0.3165558, "nm" ), "epsilon": ( 0.65017032, "kJ/mol" ) } },
                { "sigma": "Geometric", "epsilon": "Geometric" } ),
    "LJ8_6":  ( { "ho": { "sigma": ( 0.14, "nm" ), "epsilon": ( 0.2, "kJ/mol" ) },
                  "o3": { "sigma": ( 0.35, "nm" ), "epsilon": ( 0.65, "kJ/mol" ) } },
                { "sigma": "Geometric", "epsilon": "Geometric" } ),
    "LJ14_7": ( { "ho": { "sigma": ( 0.16, "nm" ), "epsilon": ( 0.1, "kJ/mol" ), "gamma": ( 0.10, "" ), "delta": ( 0.09, "" ) },
                  "o3": { "sigma": ( 0.36, "nm" ), "epsilon": ( 0.6, "kJ/mol" ), "gamma": ( 0.12, "" ), "delta": ( 0.07, "" ) } },
                { "sigma": "Geometric", "epsilon": "Geometric", "gamma": "Arithmetic", "delta": "Arithmetic" } ),
    "WANG_BUCKINGHAM": ( { "ho": { "sigma": ( 0.18, "nm" ), "epsilon": ( 0.1, "kJ/mol" ), "gamma": ( 11, "" ) },
                           "o3": { "sigma": ( 0.35, "nm" ), "epsilon": ( 0.7, "kJ/mol" ), "gamma": ( 13, "" ) } },
                         { "sigma": "Geometric", "epsilon": "Geometric", "gamma": "Geometric" } ),
    # With delta = 6 this is the Wang-Buckingham potential
    "GENERALIZED_BUCKINGHAM": ( { "ho": { "rmin": ( 0.18, "nm" ), "epsilon": ( 0.1, "kJ/mol" ), "gamma": ( 11, "" ), "delta": ( 6, "" ) },
                                  "o3": { "rmin": ( 0.36, "nm" ), "epsilon": ( 0.6, "kJ/mol" ), "gamma": ( 13, "" ), "delta": ( 6, "" ) } },
                                { "rmin": "Geometric", "epsilon": "Geometric", "gamma": "Geometric", "delta": "Geometric" } ),
    "BUCKINGHAM": ( { "ho": { "Abh": ( 10000, "kJ/mol" ),  "bbh": ( 40, "1/nm" ), "c6bh": ( 0.0002, "kJ/mol nm6" ) },
                      "o3": { "Abh": ( 200000, "kJ/mol" ), "bbh": ( 35, "1/nm" ), "c6bh": ( 0.003, "kJ/mol nm6" ) } },
                    { "Abh": "Geometric", "bbh": "Arithmetic", "c6bh": "Geometric" } ),
    "TT2b": ( { "ho": { "Att2b": ( 10000, "kJ/mol" ), "bExchtt2b": ( 40, "1/nm" ), "bDisptt2b": ( 38, "1/nm" ),
                        "c6tt2b": ( 0.0002, "kJ/mol nm6" ), "c8tt2b": ( 5e-6, "kJ/mol nm8" ),
                        "c10tt2b": ( 1e-7, "kJ/mol nm10" ) },
                "o3": { "Att2b": ( 200000, "kJ/mol" ), "bExchtt2b": ( 35, "1/nm" ), "bDisptt2b": ( 33, "1/nm" ),
                        "c6tt2b": ( 0.003, "kJ/mol nm6" ), "c8tt2b": ( 1e-4, "kJ/mol nm8" ),
                        "c10tt2b": ( 3e-6, "kJ/mol nm10" ) } },
              { "Att2b": "Geometric", "bExchtt2b": "Arithmetic", "bDisptt2b": "Arithmetic",
                "c6tt2b": "Geometric", "c8tt2b": "Geometric", "c10tt2b": "Geometric" } ),
    # This potential has a parameter c6 of its own
    "SLATER_ISA_TT": ( { "ho": { "A": ( 1000, "kJ/mol" ), "bExch": ( 40, "1/nm" ), "bDisp": ( 38, "1/nm" ),
                                 "c6": ( 0.0002, "kJ/mol nm6" ), "c8": ( 5e-6, "kJ/mol nm8" ),
                                 "c10": ( 1e-7, "kJ/mol nm10" ) },
                         "o3": { "A": ( 20000, "kJ/mol" ), "bExch": ( 35, "1/nm" ), "bDisp": ( 33, "1/nm" ),
                                 "c6": ( 0.003, "kJ/mol nm6" ), "c8": ( 1e-4, "kJ/mol nm8" ),
                                 "c10": ( 3e-6, "kJ/mol nm10" ) } },
                       { "A": "Geometric", "bExch": "Arithmetic", "bDisp": "Arithmetic",
                         "c6": "Geometric", "c8": "Geometric", "c10": "Geometric" } )
}

def vanDerWaals(function:str, parameters:dict=None, rules:dict=None)->str:
    """ The Van der Waals interaction of a model for LJPME, with other parameters or rules if given """
    myparameters, myrules = ljpmeModels[function]
    return oc.interaction("VANDERWAALS", function, parameters or myparameters,
                          rules=rules or myrules, options={ "nexcl": 2 })

class WaterBoxTestBase(PeriodicTestBase):
    """ A box of SPC/E water with other interactions """
    nwater    = 4
    cutoff    = 0.6
    tolerance = 1e-6

    def forceField(self, name:str, vdw:str, coulomb:str=None, rows:dict=None)->str:
        """
        \return the OpenMM force field file for SPC/E with another Van der
        Waals interaction and, if given, another Coulomb interaction and
        other rows of the particle types
        """
        ff           = os.path.join(self.workDir, name + ".xml")
        interactions = { "VANDERWAALS": vdw }
        if coulomb:
            interactions["COULOMB"] = coulomb
        oc.editForceField(spce, ff, interactions, rows=rows)
        water = os.path.join(self.workDir, "water.pdb")
        oc.waterBox(water, n=1)
        xmlFile, _ = oc.openmmFiles(alexandria, ff, water, self.workDir, label=name)
        return xmlFile

    def simulation(self, xmlFile:str, label:str, method:str, cutoff:float=None, extra:str="", nwater:int=None):
        """
        \return a simulation of a box of water, to be closed by the caller.
        The extra settings replace those of the same name, nwater is the
        number of waters along an edge of the box if not that of the class.
        """
        nwater  = nwater or self.nwater
        pdbFile = os.path.join(self.workDir, "box%d.pdb" % nwater)
        if not os.path.exists(pdbFile):
            oc.waterBox(pdbFile, n=nwater)
        settings = ( "nonbondedMethod = %s\nnonbondedCutoff = %g*nanometers\newaldErrorTolerance = %g\n"
                     "useDispersionCorrection = False\n" % ( method, cutoff or self.cutoff, self.tolerance ) )
        return oc.openmmSimulation(xmlFile, pdbFile, self.workDir, settings + extra, label=label)

    @staticmethod
    def excludedPairs(force)->set:
        """ \return the excluded pairs of particles of a custom nonbonded force, the lowest index first """
        excluded = set()
        for i in range(force.getNumExclusions()):
            iatom, jatom = force.getExclusionParticles(i)
            excluded.add(( min(iatom, jatom), max(iatom, jatom) ))
        return excluded

    def pairs(self, sim, cutoff:float)->list:
        """ \return the pairs of particles within the cut-off, with the distance of the nearest image """
        import openmm.unit as unit
        state = sim.simulation.context.getState(getPositions=True)
        x     = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        box   = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
        found = []
        for i in range(len(x)):
            for j in range(i+1, len(x)):
                r2 = 0
                for m in range(3):
                    dx  = x[i][m]-x[j][m]
                    dx -= box[m][m]*round(dx/box[m][m])
                    r2 += dx*dx
                if r2 < cutoff*cutoff:
                    found.append(( i, j, math.sqrt(r2) ))
        return found

class LJPMETest(WaterBoxTestBase):
    """
    LJPME with a custom force for the Van der Waals potential. OpenMM
    computes the dispersion -sqrt(C_i*C_j)/r^6 of all pairs of particles
    in reciprocal space, the custom force adds the difference with the
    potential of the force field for the pairs within the cut-off, shifted
    such that it is zero at the cut-off, and the excluded pairs are taken
    out. The coefficients C_i are fitted to those that the pairs of kinds
    of particles should have, and what remains is corrected for assuming
    a uniform density beyond the cut-off.
    """
    residualForce = "VanderWaalsPMEResidualCorrection"

    def shiftSum(self, sim, cutoff:float=None)->float:
        """ \return the sum of the shifts of the potential of the pairs within the cut-off that are not excluded """
        excluded = self.excludedPairs(sim.custom_vdw)
        return sum(sim.ljpme_shift[sim.ljpme_kind[i]][sim.ljpme_kind[j]]
                   for i, j, _ in self.pairs(sim, cutoff or self.cutoff) if not ( i, j ) in excluded)

    @staticmethod
    def kindCoefficients(sim)->list:
        """ \return the dispersion coefficient of each kind of particle """
        return [ sim.dispersion[sim.ljpme_kind.index(a)] for a in range(len(sim.ljpme_kinds)) ]

    @staticmethod
    def pairPotential(force):
        """
        \return a function of two sets of parameters and a distance that
        gives the energy of two particles with a copy of a custom
        nonbonded force, without cut-off
        """
        import openmm
        pair = openmm.CustomNonbondedForce(force.getEnergyFunction())
        for i in range(force.getNumGlobalParameters()):
            pair.addGlobalParameter(force.getGlobalParameterName(i), force.getGlobalParameterDefaultValue(i))
        for i in range(force.getNumPerParticleParameters()):
            pair.addPerParticleParameter(force.getPerParticleParameterName(i))
        for i in range(force.getNumTabulatedFunctions()):
            table = force.getTabulatedFunction(i)
            pair.addTabulatedFunction(force.getTabulatedFunctionName(i),
                                      openmm.Discrete2DFunction(*table.getFunctionParameters()))
        pair.setNonbondedMethod(openmm.CustomNonbondedForce.NoCutoff)
        system = openmm.System()
        for i in range(2):
            system.addParticle(1.0)
            pair.addParticle(force.getParticleParameters(0))
        system.addForce(pair)
        context = openmm.Context(system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
        current = []
        def energy(pa, pb, r:float)->float:
            if current != [ pa, pb ]:
                pair.setParticleParameters(0, pa)
                pair.setParticleParameters(1, pb)
                pair.updateParametersInContext(context)
                current[:] = [ pa, pb ]
            context.setPositions([ openmm.Vec3(0, 0, 0), openmm.Vec3(r, 0, 0) ])
            return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(openmm.unit.kilojoule_per_mole)
        return energy

    @staticmethod
    def gridTerm(alpha:float, r:float)->float:
        """ \return what the reciprocal space gives a pair with a dispersion coefficient of one, with the opposite sign """
        x2 = (alpha*r)**2
        return (1-math.exp(-x2)*(1+x2+0.5*x2*x2))/r**6

    def test_native_and_custom_force(self):
        """
        Lennard-Jones on the oxygens and the hydrogens with the same sigma
        for both, such that the combination rule for sigma does not matter.
        OpenMM computes this with its NonbondedForce for an arithmetic
        sigma, and the interface does with a custom force for a geometric
        sigma. The excluded pairs have Lennard-Jones parameters here.
        The energies are the same if the custom force uses the dispersion
        coefficients of the NonbondedForce, 4*epsilon*sigma^6: both shift
        the potential of each pair to zero at the cut-off. The custom
        force has a correction in addition, for the difference between
        these coefficients and those of the potential beyond the cut-off.
        """
        from act_openmm import ActOpenMMSim
        import openmm.unit as unit
        sigma      = 0.25
        epsilon    = { "ho": 0.2, "o3": 0.65 }
        parameters = { key: { "sigma": ( sigma, "nm" ), "epsilon": ( value, "kJ/mol" ) } for key, value in epsilon.items() }
        energy     = {}

        def lennardJones(sim, force)->list:
            names = [ force.getPerParticleParameterName(i) for i in range(force.getNumPerParticleParameters()) ]
            isig  = names.index("sigma")
            ieps  = names.index("epsilon")
            return [ 4*force.getParticleParameters(i)[ieps]*force.getParticleParameters(i)[isig]**6
                     for i in range(force.getNumParticles()) ]

        for label, rule in [ ( "native", "Arithmetic" ), ( "custom", "Geometric" ) ]:
            xmlFile = self.forceField(label, vanDerWaals("LJ12_6", parameters=parameters,
                                                         rules={ "sigma": rule, "epsilon": "Geometric" }))
            with mock.patch.object(ActOpenMMSim, "dispersion_coefficients", lennardJones):
                sim = self.simulation(xmlFile, label, "LJPME")
            try:
                self.assertEqual(label == "native", sim.useOpenMMForce)
                energy[label], forces = oc.openmmEnergies(sim)
                if label == "custom":
                    customShift = self.shiftSum(sim)
                    residual    = forces[self.residualForce]
                if label == "native":
                    # The shift of the potential of OpenMM
                    nb       = sim.nonbondedforce
                    excluded = set()
                    for i in range(nb.getNumExceptions()):
                        iatom, jatom, *_ = nb.getExceptionParameters(i)
                        excluded.add(( min(iatom, jatom), max(iatom, jatom) ))
                    eps   = [ nb.getParticleParameters(i)[2].value_in_unit(unit.kilojoule_per_mole)
                              for i in range(nb.getNumParticles()) ]
                    s6    = (sigma/self.cutoff)**6
                    grid  = self.gridTerm(sim.alphaPME, self.cutoff)
                    shift = 0
                    for i, j, _ in self.pairs(sim, self.cutoff):
                        if not ( i, j ) in excluded:
                            eij    = math.sqrt(eps[i]*eps[j])
                            shift -= 4*eij*(s6*s6-s6) + 4*eij*sigma**6*grid
            finally:
                sim.txt.close()
        self.assertGreater(abs(shift), 0.1)
        self.assertAlmostEqual(shift, customShift, delta=1e-6)
        self.assertGreater(abs(residual), 0.01)
        self.assertAlmostEqual(energy["native"], energy["custom"] - residual,
                               delta=2e-4 + 1e-8*abs(energy["native"]))

    def test_dispersion_coefficients(self):
        """
        The dispersion coefficient that two particles of the same kind
        should have is such that what the reciprocal space part gives
        beyond the cut-off rc, -C (1-g(r))/r^6, has the integral of their
        potential there. Without g that is C = -3 rc^3 int_rc^infinity r^2
        V(r) dr. With the combination rules of these models the fitted
        coefficients are close to that.
        """
        rc = self.cutoff
        def lennardJones(p):
            # 4 epsilon sigma^6 less the repulsion beyond the cut-off
            return 4*p["epsilon"]*p["sigma"]**6*(1-(p["sigma"]/rc)**6/3)
        def buckingham(p):
            A, b  = p["Abh"], p["bbh"]
            return p["c6bh"] - 3*rc**3*A*math.exp(-b*rc)*(rc*rc/b + 2*rc/b**2 + 2/b**3)
        def wangBuckingham(p):
            # The equation of the reference manual of ACT, without the
            # exponential term, which is 2e-5 of the other at the cut-off
            s, g = p["sigma"], p["gamma"]
            return p["epsilon"]*(3+g)/g*rc**3*s**3*(math.pi-2*math.atan((rc/s)**3))
        for function, expected, relative in [ ( "LJ12_6", lennardJones, 1e-7 ),
                                              ( "BUCKINGHAM", buckingham, 1e-7 ),
                                              ( "WANG_BUCKINGHAM", wangBuckingham, 1e-4 ) ]:
            with self.subTest(function=function):
                sim = self.simulation(self.forceField(function, vanDerWaals(function)), function, "LJPME")
                try:
                    force = sim.custom_vdw
                    names = [ force.getPerParticleParameterName(i) for i in range(force.getNumPerParticleParameters()) ]
                    self.assertEqual(sim.system.getNumParticles(), len(sim.dispersion))
                    # The part of the dispersion beyond the cut-off that
                    # the reciprocal space part has: nearly all of it
                    grid = 3*sim.ljpme_norm
                    self.assertLess(grid, 1)
                    self.assertGreater(grid, 0.9999)
                    # Oxygen and hydrogen
                    self.assertEqual(2, len(sim.ljpme_kinds))
                    for index in range(6):
                        params = dict(zip(names, force.getParticleParameters(index)))
                        kind   = sim.ljpme_kind[index]
                        self.assertEqual(tuple(force.getParticleParameters(index))[:len(sim.ljpme_kinds[kind])],
                                         sim.ljpme_kinds[kind])
                        c6     = expected(params)/grid
                        self.assertGreater(c6, 0)
                        self.assertAlmostEqual(c6, sim.ljpme_target[kind][kind], delta=relative*c6,
                                               msg="%s particle %d" % ( function, index ))
                        self.assertAlmostEqual(c6, sim.dispersion[index], delta=0.03*c6,
                                               msg="%s particle %d" % ( function, index ))
                        # The reciprocal space part of OpenMM uses 4 epsilon sigma^6
                        _, sigma, epsilon = sim.nonbondedforce.getParticleParameters(index)
                        self.assertAlmostEqual(sim.dispersion[index], 4*sim.get_value(epsilon)*sim.get_value(sigma)**6,
                                               delta=1e-12*c6)
                finally:
                    sim.txt.close()

    def test_direct_space_and_exclusions(self):
        """
        With LJPME the Van der Waals force has, in addition to the
        potential that it has with PME, the term that takes out the
        reciprocal space part for the pairs within the cut-off and the
        shift of each pair, and the correction force takes out the
        reciprocal space part for the excluded pairs.
        """
        for function in ljpmeModels:
            with self.subTest(function=function):
                xmlFile = self.forceField(function, vanDerWaals(function))
                vdw     = {}
                for method in [ "PME", "LJPME" ]:
                    sim = self.simulation(xmlFile, function + method, method)
                    try:
                        _, forces   = oc.openmmEnergies(sim)
                        vdw[method] = forces["VanderWaals" + function]
                        if method == "LJPME":
                            excluded = self.excludedPairs(sim.custom_vdw)
                            c6     = sim.dispersion
                            direct = 0
                            excl   = 0
                            for i, j, r in self.pairs(sim, self.cutoff):
                                term = math.sqrt(c6[i]*c6[j])*self.gridTerm(sim.alphaPME, r)
                                if ( i, j ) in excluded:
                                    excl += term
                                else:
                                    direct += term + sim.ljpme_shift[sim.ljpme_kind[i]][sim.ljpme_kind[j]]
                            # Three excluded pairs in each water
                            self.assertEqual(3*self.nwater**3, len(excluded))
                            self.assertGreater(excl, 0.01)
                            self.assertAlmostEqual(excl, forces["VanderWaalsPMEExclusionCorrection"],
                                                   delta=1e-6 + 1e-9*excl)
                    finally:
                        sim.txt.close()
                self.assertGreater(abs(direct), 1.0)
                self.assertAlmostEqual(direct, vdw["LJPME"] - vdw["PME"],
                                       delta=1e-5 + 1e-9*( abs(vdw["PME"]) + direct ))

    # Models with combination rules for which the dispersion coefficient of
    # a pair is not the geometric mean of those of the particles: an
    # arithmetic mean of sigma, and the usual rules of the 14-7 potential,
    # which decays as 1/r^7. The hydrogen is larger than in the models above.
    otherModels = {
        "LJ8_6":  ( { "ho": { "sigma": ( 0.22, "nm" ), "epsilon": ( 0.15, "kJ/mol" ) },
                      "o3": { "sigma": ( 0.35, "nm" ), "epsilon": ( 0.65, "kJ/mol" ) } },
                    { "sigma": "Arithmetic", "epsilon": "Geometric" } ),
        "LJ14_7": ( { "ho": { "sigma": ( 0.24, "nm" ), "epsilon": ( 0.1, "kJ/mol" ), "gamma": ( 0.10, "" ), "delta": ( 0.09, "" ) },
                      "o3": { "sigma": ( 0.36, "nm" ), "epsilon": ( 0.6, "kJ/mol" ), "gamma": ( 0.12, "" ), "delta": ( 0.07, "" ) } },
                    { "sigma": "Volumetric", "epsilon": "Geometric", "gamma": "Arithmetic", "delta": "Arithmetic" } )
    }

    def otherForceField(self, function:str)->str:
        parameters, rules = self.otherModels[function]
        return self.forceField("other" + function, vanDerWaals(function, parameters=parameters, rules=rules))

    # The largest change of the energy with the cut-off that is accepted, in
    # kJ/mol per molecule, for cut-offs from 0.6 to 0.9 nm. For potentials
    # with a dispersion that is a geometric mean it is small. It is larger
    # for the Tang-Toennies potential, of which the higher dispersion terms
    # are summed as 1/r^6 beyond the cut-off, and largest for the models
    # with other combination rules, where the fit leaves a remainder that
    # is corrected for a uniform density only.
    cutoffTolerance = { "LJ12_6": 0.002, "WANG_BUCKINGHAM": 0.003, "BUCKINGHAM": 0.002, "TT2b": 0.01,
                        "other LJ8_6": 0.02, "other LJ14_7": 0.02 }

    def test_energy_does_not_depend_on_cutoff(self):
        """
        The energy with a plain cut-off for the Van der Waals potential
        (PME) changes with the cut-off, that with LJPME hardly, since the
        interactions beyond the cut-off are in reciprocal space. This is
        the test of the whole scheme: the coefficients of the pairs, their
        fit and the correction for what it leaves. The shift of the
        potential of each pair within the cut-off is a constant that does
        depend on the cut-off, by construction; it is left out of the
        comparison and becomes small for a long cut-off.
        """
        nedge   = 6
        nwater  = nedge**3
        cutoffs = [ 0.6, 0.75, 0.9 ]
        cases   = [ ( function, self.forceField(function, vanDerWaals(function)) )
                    for function in [ "LJ12_6", "WANG_BUCKINGHAM", "BUCKINGHAM", "TT2b" ] ]
        cases  += [ ( "other " + function, self.otherForceField(function) ) for function in self.otherModels ]
        self.assertEqual(sorted(self.cutoffTolerance.keys()), sorted(label for label, _ in cases))
        for label, xmlFile in cases:
            with self.subTest(label=label):
                plain  = []
                ljpme  = []
                shifts = []
                for cutoff in cutoffs:
                    name = "".join(c for c in label if c.isalnum()) + "%g" % cutoff
                    sim  = self.simulation(xmlFile, "plain" + name, "PME", cutoff, nwater=nedge)
                    try:
                        plain.append(oc.openmmEnergies(sim)[0]/nwater)
                    finally:
                        sim.txt.close()
                    sim  = self.simulation(xmlFile, "ljpme" + name, "LJPME", cutoff, nwater=nedge)
                    try:
                        shifts.append(self.shiftSum(sim, cutoff)/nwater)
                        ljpme.append(oc.openmmEnergies(sim)[0]/nwater - shifts[-1])
                    finally:
                        sim.txt.close()
                message = ( "%s, cut-offs %s nm, in kJ/mol per molecule: plain cut-off %s, LJPME without the shifts %s, the shifts %s" %
                            ( label, str(cutoffs), str([ round(e, 4) for e in plain ]),
                              str([ round(e, 4) for e in ljpme ]), str([ round(e, 4) for e in shifts ]) ) )
                self.assertGreater(max(plain) - min(plain), 0.5, message)
                self.assertLess(max(ljpme) - min(ljpme), self.cutoffTolerance[label], message)
                # The shifts vanish for a long cut-off
                self.assertLess(abs(shifts[-1]), 0.5*abs(shifts[0]), message)

    @staticmethod
    def squares(target, weight, coefficients:list)->float:
        """ \return the weighted sum of squares that the fit of the dispersion coefficients minimizes """
        total = 0.0
        for a in range(len(coefficients)):
            for b in range(a, len(coefficients)):
                total += weight[a][b]*( math.sqrt(coefficients[a]*coefficients[b]) - target[a][b] )**2
        return total

    def test_fit_over_all_pairs(self):
        """
        With combination rules for which the coefficient of a pair is not
        the geometric mean of those of the particles, the coefficients of
        the particles are fitted to those of all pairs, weighted by the
        number of pairs: the fit is better than with the coefficients of
        two particles of the same kind, and it is a minimum. What remains
        is the constant of the correction.
        """
        for function in self.otherModels:
            with self.subTest(function=function):
                sim = self.simulation(self.otherForceField(function), "fit" + function, "LJPME")
                try:
                    _, forces = oc.openmmEnergies(sim)
                    box       = sim.simulation.context.getState().getPeriodicBoxVolume()
                finally:
                    sim.txt.close()
                target = sim.ljpme_target
                weight = sim.ljpme_pair_weights()
                fitted = self.kindCoefficients(sim)
                self.assertEqual(2, len(fitted))
                # Two hydrogens for each oxygen; a particle is half a pair with itself
                nwater = self.nwater**3
                counts = sorted([ nwater, 2*nwater ])
                self.assertEqual(sorted([ weight[0][0], weight[1][1], weight[0][1] ]),
                                 sorted([ 0.5*counts[0]**2, 0.5*counts[1]**2, counts[0]*counts[1] ]))
                # The geometric mean of the coefficients of two particles of
                # the same kind is not that of the pair here
                like     = [ target[0][0], target[1][1] ]
                mismatch = abs(math.sqrt(like[0]*like[1]) - target[0][1])/target[0][1]
                self.assertGreater(mismatch, 0.02, "The rules of this model give a geometric mean")
                best = self.squares(target, weight, fitted)
                self.assertLess(best, 0.2*self.squares(target, weight, like))
                for a in range(2):
                    for factor in [ 0.99, 1.01 ]:
                        other     = list(fitted)
                        other[a] *= factor
                        self.assertGreater(self.squares(target, weight, other), best)
                # The correction for what the fit leaves
                rc       = self.cutoff
                constant = 0.0
                for a in range(2):
                    for b in range(a, 2):
                        constant += ( 4*math.pi*sim.ljpme_norm/rc**3*weight[a][b]*
                                      ( math.sqrt(fitted[a]*fitted[b]) - target[a][b] ) )
                self.assertAlmostEqual(constant, sim.ljpme_residual, delta=1e-12*abs(constant))
                self.assertAlmostEqual(constant/box.value_in_unit(box.unit), forces[self.residualForce],
                                       delta=1e-9*abs(forces[self.residualForce]))

    def imageSum(self, sim, cutoff:float, radius:float=1.9)->float:
        """
        The Van der Waals energy of all pairs of particles and their
        periodic images at a distance beyond the cut-off, from the
        potential of a simulation with a plain cut-off (PME): the sum to
        a radius, and beyond that a uniform density.
        """
        import numpy as np
        import openmm.unit as unit
        force  = sim.custom_vdw
        energy = self.pairPotential(force)
        params = [ tuple(force.getParticleParameters(i)) for i in range(force.getNumParticles()) ]
        kinds  = sorted(set(params))
        kind   = np.array([ kinds.index(p) for p in params ])
        state  = sim.simulation.context.getState(getPositions=True)
        x      = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        box    = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)[0][0]
        nmax   = int(math.ceil(radius/box)) + 1
        images = box*np.array([ ( i, j, k ) for i in range(-nmax, nmax+1) for j in range(-nmax, nmax+1)
                                for k in range(-nmax, nmax+1) ])
        width  = 0.001
        edges  = np.arange(cutoff, radius + 0.5*width, width)
        hist   = { ( a, b ): np.zeros(len(edges)-1) for a in range(len(kinds)) for b in range(a, len(kinds)) }
        for i in range(len(x)):
            # The particles j >= i and their images; a particle is half a pair with its own image
            dist   = np.sqrt(np.sum(( ( x[i:] - x[i] )[None, :, :] + images[:, None, :] )**2, axis=2))
            factor = np.ones(len(x) - i)
            factor[0] = 0.5
            for b in range(len(kinds)):
                mine = kind[i:] == b
                key  = ( min(kind[i], b), max(kind[i], b) )
                hist[key] += np.histogram(dist[:, mine], bins=edges,
                                          weights=np.broadcast_to(factor[mine], dist[:, mine].shape))[0]
        centers = 0.5*( edges[1:] + edges[:-1] )
        total   = 0.0
        nodes, weights = np.polynomial.legendre.leggauss(48)
        for ( a, b ), h in hist.items():
            total += sum(n*energy(kinds[a], kinds[b], float(r)) for n, r in zip(h, centers) if n > 0)
            # Beyond the radius: the integral of 4 pi r^2 V(r) over the volume of the box, for each pair
            npair    = np.sum(kind == a)*np.sum(kind == b)*( 0.5 if a == b else 1.0 )
            integral = 0.0
            for node, weight in zip(nodes, weights):
                u = 0.5*( node + 1 )
                r = edges[-1]/u
                integral += 0.5*weight*energy(kinds[a], kinds[b], float(r))*r**4/edges[-1]
            total += npair*4*math.pi*integral/box**3
        return total

    def test_long_range_energy(self):
        """
        What LJPME adds to the energy with a plain cut-off (PME), without
        the shifts of the pairs within the cut-off, is the energy of the
        pairs beyond the cut-off, which is summed over the periodic images
        here. For a model with coefficients that are a geometric mean the
        reciprocal space part does this, for the other models the fit and
        the correction are needed.
        """
        nwater = self.nwater**3
        for label, xmlFile, tolerance in [ ( "WANG_BUCKINGHAM", self.forceField("WANG_BUCKINGHAM", vanDerWaals("WANG_BUCKINGHAM")), 0.015 ),
                                           ( "other LJ8_6", self.otherForceField("LJ8_6"), 0.03 ),
                                           ( "other LJ14_7", self.otherForceField("LJ14_7"), 0.03 ) ]:
            for cutoff in [ 0.5, 0.6 ]:
                with self.subTest(label=label, cutoff=cutoff):
                    name = "".join(c for c in label if c.isalnum()) + "%g" % cutoff
                    sim  = self.simulation(xmlFile, "pme" + name, "PME", cutoff)
                    try:
                        plain, _ = oc.openmmEnergies(sim)
                        exact    = self.imageSum(sim, cutoff)
                    finally:
                        sim.txt.close()
                    sim = self.simulation(xmlFile, "ljpme" + name, "LJPME", cutoff)
                    try:
                        energy, forces = oc.openmmEnergies(sim)
                        ljpme          = energy - self.shiftSum(sim, cutoff) - plain
                    finally:
                        sim.txt.close()
                    # More than a tenth of a kJ/mol per molecule
                    self.assertLess(exact, -0.1*nwater)
                    self.assertAlmostEqual(exact, ljpme, delta=tolerance*abs(exact),
                                           msg="%s cut-off %g: %g per molecule from the images, %g with LJPME, of which %g from the correction" %
                                           ( label, cutoff, exact/nwater, ljpme/nwater, forces.get(self.residualForce, 0)/nwater ))

    def test_energy_is_continuous_at_cutoff(self):
        """
        With the shift of each pair of kinds of particles the Van der
        Waals force is zero at the cut-off, where the potential of the
        pair goes from that of the force field to what the reciprocal
        space part gives. With a switching function there is no shift.
        """
        cases = [ ( function, self.forceField(function, vanDerWaals(function)) ) for function in ljpmeModels ]
        cases += [ ( "other " + function, self.otherForceField(function) ) for function in self.otherModels ]
        for label, xmlFile in cases:
            with self.subTest(label=label):
                sim = self.simulation(xmlFile, "".join(c for c in label if c.isalnum()), "LJPME")
                try:
                    force  = sim.custom_vdw
                    energy = self.pairPotential(force)
                    kinds  = {}
                    for index in range(force.getNumParticles()):
                        kinds.setdefault(sim.ljpme_kind[index], tuple(force.getParticleParameters(index)))
                    self.assertEqual(2, len(kinds))
                    for a in kinds:
                        for b in kinds:
                            inside = energy(kinds[a], kinds[b], self.cutoff*( 1 - 1e-10 ))
                            half   = energy(kinds[a], kinds[b], 0.5*self.cutoff)
                            self.assertLess(abs(inside), 1e-8, "%s kinds %d %d" % ( label, a, b ))
                            self.assertGreater(abs(half), 1e-4)
                            self.assertNotEqual(0.0, sim.ljpme_shift[a][b])
                            self.assertEqual(sim.ljpme_shift[a][b], sim.ljpme_shift[b][a])
                finally:
                    sim.txt.close()
        sim = self.simulation(cases[0][1], "switch", "LJPME",
                              extra="useSwitchingFunction = True\nSwitchDistance = 0.5\n")
        try:
            self.assertEqual(0, sim.custom_vdw.getNumTabulatedFunctions())
            self.assertTrue(sim.custom_vdw.getUseSwitchingFunction())
            self.assertEqual(0.0, max(abs(shift) for row in sim.ljpme_shift for shift in row))
            energy, _ = oc.openmmEnergies(sim)
            self.assertTrue(math.isfinite(energy))
        finally:
            sim.txt.close()

    def test_single_precision(self):
        """
        Most platforms of OpenMM compute in single precision: the energy
        of each force with LJPME is that of the reference platform, in
        double precision, to the digits that single precision has.
        """
        import openmm
        try:
            openmm.Platform.getPlatformByName("CPU")
        except Exception:
            self.skipTest("No CPU platform in OpenMM")
        xmlFile = self.otherForceField("LJ8_6")
        forces  = {}
        for platform in [ "Reference", "CPU" ]:
            sim = self.simulation(xmlFile, "single" + platform, "LJPME",
                                  extra="usePlatform = %s\n" % platform)
            try:
                self.assertEqual(platform, sim.simulation.context.getPlatform().getName())
                _, forces[platform] = oc.openmmEnergies(sim)
            finally:
                sim.txt.close()
        self.assertEqual(sorted(forces["Reference"].keys()), sorted(forces["CPU"].keys()))
        scale = max(abs(value) for value in forces["Reference"].values())
        for name, value in forces["Reference"].items():
            self.assertAlmostEqual(value, forces["CPU"][name], delta=2e-5*scale, msg=name)

    def test_slow_decay_is_refused(self):
        """ A potential that decays as 1/r^3 has no integral beyond the cut-off """
        parameters = { key: dict(value, delta=( 3, "" ))
                       for key, value in ljpmeModels["GENERALIZED_BUCKINGHAM"][0].items() }
        xmlFile    = self.forceField("slow", vanDerWaals("GENERALIZED_BUCKINGHAM", parameters=parameters))
        with self.assertRaises(SystemExit) as context:
            self.simulation(xmlFile, "slow", "LJPME")
        self.assertIn("decays too slowly", str(context.exception))

    def test_correction_at_zero_distance(self):
        """
        The correction for an excluded pair is finite for two particles at
        the same position, a shell on its core, and continuous where the
        series for short distances takes over.
        """
        import openmm, openmm.unit as unit
        sim = self.simulation(self.forceField("LJ12_6", vanDerWaals("LJ12_6")), "zero", "LJPME")
        sim.txt.close()
        alpha  = sim.alphaPME
        system = openmm.System()
        for i in range(2):
            system.addParticle(1.0)
        bond = openmm.CustomBondForce(sim.vdw_pme_excl_corr_expression)
        bond.addPerBondParameter("act_c6")
        bond.addBond(0, 1, [ 1.0 ])
        system.addForce(bond)
        context = openmm.Context(system, openmm.VerletIntegrator(0.001),
                                 openmm.Platform.getPlatformByName("Reference"))
        def energy(r:float)->float:
            context.setPositions([ openmm.Vec3(0, 0, 0), openmm.Vec3(r, 0, 0) ])
            state = context.getState(getEnergy=True, getForces=True)
            force = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer)
            self.assertTrue(all(math.isfinite(f) for f in force.flatten()), "force at %g nm" % r)
            return state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        def expected(x:float)->float:
            # The whole series for short distances, where gridTerm is the
            # difference of two numbers close to one
            if x > 1:
                return self.gridTerm(alpha, x/alpha)
            return alpha**6*sum((-1)**k*x**(2*k)/( 2*math.factorial(k)*(k+3) ) for k in range(30))
        self.assertAlmostEqual(alpha**6/6, energy(0.0), delta=1e-9*alpha**6)
        # Below and above x = alpha*r = 0.3, and far beyond
        for x in [ 0.01, 0.1, 0.2999, 0.3001, 1.0, 3.0 ]:
            self.assertAlmostEqual(expected(x), energy(x/alpha), delta=1e-7*alpha**6/6, msg="x = %g" % x)
        self.assertAlmostEqual(expected(1.0), self.gridTerm(alpha, 1.0/alpha), delta=1e-9*alpha**6)

class SlaterPeriodicTest(WaterBoxTestBase):
    """
    Slater charges of the first row with a cut-off and with particle mesh
    Ewald. The reciprocal space part and the correction for the excluded
    pairs are those of point charges, hence the energy differs from that
    of point charges by the screening of the pairs within the cut-off
    that are not excluded.
    """

    @staticmethod
    def screening(r:float, zi:float, zj:float)->float:
        """ \return the Coulomb integral of two 1s Slater charges, or point charges with width zero, times r """
        if zi == 0 and zj == 0:
            return 1.0
        if zi == 0 or zj == 0:
            z = zi + zj
            return 1 - ( 1 + z*r )*math.exp(-2*z*r)
        a = zi*r
        b = zj*r
        if zi == zj:
            return 1 - math.exp(-2*a)*( 24 + 33*a + 18*a*a + 4*a**3 )/24
        dif = a*a - b*b
        return ( ( dif**3 + math.exp(-2*a)*b**4*( -3*a*a - a**3 + b*b + a*b*b )
                   - math.exp(-2*b)*a**4*( a*a*( 1 + b ) - b*b*( 3 + b ) ) )/
                 ( ( a - b )**3*( a + b )**3 ) )

    def test_screening_within_cutoff(self):
        from act_openmm import ONE_4PI_EPS0
        def coulomb(function:str, zetaH:float, zetaO:float)->str:
            return oc.interaction("COULOMB", function,
                                  { "ho_z": { "zeta": ( zetaH, "1/nm" ) }, "o3_z": { "zeta": ( zetaO, "1/nm" ) } },
                                  options={ "epsilonr": "1.0", "nexcl": 2 })
        vdw      = vanDerWaals("LJ14_7")
        pointXml = self.forceField("point", vdw, coulomb("COULOMB_POINT", 0.0, 0.0))
        point    = {}
        # The oxygen is of the first row here, OpenMM has no other Slater charges
        for zetaH, zetaO in [ ( 14.0, 9.0 ), ( 5.0, 22.0 ), ( 8.0, 8.0 ), ( 0.0, 7.0 ) ]:
            name      = "slater_%g_%g" % ( zetaH, zetaO )
            slaterXml = self.forceField(name, vdw, coulomb("COULOMB_SLATER", zetaH, zetaO),
                                        rows={ "hw": 1, "ow": 1 })
            for method in [ "CutoffPeriodic", "PME" ]:
                with self.subTest(zetaH=zetaH, zetaO=zetaO, method=method):
                    if method not in point:
                        sim = self.simulation(pointXml, "point" + method, method)
                        try:
                            point[method] = oc.openmmEnergies(sim)[1]
                        finally:
                            sim.txt.close()
                    sim = self.simulation(slaterXml, name + method, method)
                    try:
                        _, forces = oc.openmmEnergies(sim)
                        force     = sim.custom_coulomb
                        excluded  = set()
                        for i in range(force.getNumExclusions()):
                            iatom, jatom = force.getExclusionParticles(i)
                            excluded.add(( min(iatom, jatom), max(iatom, jatom) ))
                        particles = [ force.getParticleParameters(i) for i in range(force.getNumParticles()) ]
                        expected  = 0
                        for i, j, r in self.pairs(sim, self.cutoff):
                            if ( i, j ) not in excluded:
                                expected += ( ONE_4PI_EPS0*particles[i][0]*particles[j][0]*
                                              ( self.screening(r, particles[i][1], particles[j][1]) - 1 )/r )
                    finally:
                        sim.txt.close()
                    # The widths are those of the force field
                    self.assertEqual(sorted(set([ zetaH, zetaO ])), sorted(set(p[1] for p in particles)))
                    # The screening matters
                    self.assertGreater(abs(expected), 0.01)
                    self.assertAlmostEqual(expected, forces["CoulombSLATER"] - point[method]["CoulombPOINT"],
                                           delta=1e-6*( 1 + abs(expected) ))
                    # All else is as for point charges
                    for other in forces:
                        if other != "CoulombSLATER":
                            self.assertAlmostEqual(point[method][other], forces[other],
                                                   delta=1e-9*( 1 + abs(forces[other]) ), msg=other)
                    if method == "PME":
                        self.assertIn("CoulombPMEExclusionCorrection", forces)

class DispersionCorrectionTest(WaterBoxTestBase):
    """
    The long range correction of OpenMM for the custom Van der Waals force
    (useDispersionCorrection with PME), for every potential that gets it,
    see https://github.com/AlexandriaChemistry/ACT/issues/1733
    """

    @staticmethod
    def models()->dict:
        """ The parameters and combination rules of each potential that gets the correction """
        from act_openmm import VdWDict
        # The 12-6-4 potential is not in the models for LJPME
        from test_openmm_potentials import vdwParameters, vdwRules
        models = dict(ljpmeModels)
        models["LJ12_6_4"] = ( vdwParameters["LJ12_6_4"], vdwRules["LJ12_6_4"] )
        return { function: models[function] for function, props in VdWDict.items() if props.get("dispersionTail") }

    def test_every_potential(self):
        """
        The correction is what OpenMM computes from the integral of the
        potential of each pair of kinds of particles beyond the cut-off,
        for a uniform density: 2 pi N^2/V times the average of these
        integrals over all pairs, including a particle with itself. Here
        the integrals are computed in double precision.
        """
        import openmm.unit as unit
        from act_openmm import VdWDict
        models = self.models()
        self.assertIn("TT2b", models)
        self.assertIn("SLATER_ISA_TT", models)
        for function, ( parameters, rules ) in models.items():
            with self.subTest(function=function):
                xmlFile = self.forceField(function, oc.interaction("VANDERWAALS", function, parameters,
                                                                   rules=rules, options={ "nexcl": 2 }))
                energy  = {}
                for correction in [ False, True ]:
                    sim = self.simulation(xmlFile, "%s%s" % ( function, correction ), "PME",
                                          extra="useDispersionCorrection = %s\n" % correction)
                    try:
                        _, forces = oc.openmmEnergies(sim)
                        energy[correction] = forces["VanderWaals" + function]
                        self.assertEqual(correction, sim.custom_vdw.getUseLongRangeCorrection())
                        if correction:
                            force       = sim.custom_vdw
                            kinds, kind = sim.particle_kinds(force)
                            potential   = sim.pair_potential(force)
                            volume      = sim.simulation.context.getState().getPeriodicBoxVolume().value_in_unit(unit.nanometer**3)
                    finally:
                        sim.txt.close()
                self.assertTrue(all(math.isfinite(e) for e in energy.values()), str(energy))
                rc     = self.cutoff
                counts = [ kind.count(a) for a in range(len(kinds)) ]
                total  = 0.0
                for a in range(len(kinds)):
                    for b in range(a, len(kinds)):
                        # int_rc^infinity r^2 V dr
                        integral, _ = sim.tail_integrals(lambda r: potential(kinds[a], kinds[b], r), 48)
                        pairs  = counts[a]*(counts[a]+1)/2 if a == b else counts[a]*counts[b]
                        total += -integral/rc**3*pairs
                npart    = len(kind)
                expected = 2*math.pi*npart*npart*total/( npart*(npart+1)/2 )/volume
                self.assertLess(expected, -0.1)
                self.assertAlmostEqual(expected, energy[True] - energy[False], delta=1e-4*abs(expected),
                                       msg="%s: %g kJ/mol expected, %g from OpenMM" % ( function, expected, energy[True] - energy[False] ))

    def test_slow_decay_is_refused(self):
        """
        A potential that decays as 1/r^3 has no integral beyond the
        cut-off. OpenMM would stop the program; the interface stops with
        a message first.
        """
        parameters = { key: dict(value, delta=( 3, "" ))
                       for key, value in ljpmeModels["GENERALIZED_BUCKINGHAM"][0].items() }
        xmlFile    = self.forceField("slow", vanDerWaals("GENERALIZED_BUCKINGHAM", parameters=parameters))
        with self.assertRaises(SystemExit) as refused:
            self.simulation(xmlFile, "slow", "PME", extra="useDispersionCorrection = True\n")
        self.assertIn("decays too slowly", str(refused.exception))
        self.assertIn("useDispersionCorrection = False", str(refused.exception))
        # Without the correction it can be used
        sim = self.simulation(xmlFile, "slowplain", "PME")
        try:
            self.assertTrue(math.isfinite(oc.openmmEnergies(sim)[0]))
        finally:
            sim.txt.close()

    def test_not_a_number_in_single_precision(self):
        """
        A potential that is fine in double precision, but not a number in
        single precision far beyond the cut-off, where OpenMM evaluates it
        for the correction, is refused. This one has the damping of the
        Tang-Toennies potentials as it was written before issue 1733.
        """
        import io
        import openmm
        from act_openmm import ActOpenMMSim
        try:
            openmm.Platform.getPlatformByName("CPU")
        except Exception:
            self.skipTest("No CPU platform in OpenMM")
        definitions = "c=sqrt(c1*c2); x=0.5*(b1+b2)*r"
        for damping, refused in [ ( "x", True ), ( "min(x,100)", False ) ]:
            with self.subTest(damping=damping):
                force = openmm.CustomNonbondedForce("-c/r^6*(1-exp(-y)*(1+y+y^2/2+y^10/3628800)); y=%s; %s" %
                                                    ( damping, definitions ))
                for name in [ "c", "b" ]:
                    force.addPerParticleParameter(name)
                force.addParticle([ 0.003, 35.0 ])
                force.addParticle([ 0.0002, 40.0 ])
                sim = ActOpenMMSim.__new__(ActOpenMMSim)
                sim.nonbondedCutoff = 0.6
                sim.vdw             = "TT2b"
                sim.txt             = io.StringIO()
                # Fine in double precision
                self.assertTrue(sim.integrable(lambda r: sim.pair_potential(force)(( 0.003, 35.0 ), ( 0.003, 35.0 ), r)))
                if refused:
                    with self.assertRaises(SystemExit) as stopped:
                        sim.check_long_range_correction(force)
                    self.assertIn("not a number in single precision", str(stopped.exception))
                else:
                    sim.check_long_range_correction(force)

if __name__ == "__main__":
    unittest.main()

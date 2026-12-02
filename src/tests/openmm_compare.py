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
Helpers to compare the energy and the minimized structure of a compound or
a dimer in ACT with those in OpenMM, computed with the OpenMM force field
file that alexandria gentop writes and the interface in act_openmm.py. Used
by test_openmm_energies.py and test_openmm_potentials.py, see
https://github.com/AlexandriaChemistry/ACT/issues/1710

Both programs get exactly the same coordinates: those that ACT reports,
since the structure file that gentop writes for OpenMM has fewer digits.
"""

import json, math, os, re, subprocess

# Simulation parameters for a single point energy in vacuum
datTemplate = """
usePlatform                      = Reference
usePrecision                     = double
minimizationSteps                = 0
equilibrationSteps               = 0
steps                            = 0
dt                               = 0.001*picoseconds
saveEnergy                       = 0
savePdb                          = 0
saveDcd                          = 0
temperature_c                    = 300.0*kelvin
temperature_s                    = 1.0*kelvin
friction_c                       = 5.0/picosecond
friction_s                       = 20.0/picosecond
collisionFrequency               = 10.0
commremovalFrequency             = 25
useAndersenThermostat            = False
useMonteCarloBarostat            = False
useMonteCarloAnisotropicBarostat = False
nonbondedMethod                  = NoCutoff
nonbondedCutoff                  = 1.0*nanometers
dielectricConstant               = 1.0
ewaldErrorTolerance              = 1e-5
useSwitchingFunction             = False
useDispersionCorrection          = False
drudeMass                        = 0.1
maxDrudeDistance                 = 0.0
shellSeed                        = 1993
"""

# Two water molecules, residue number and coordinates in Angstrom
waterDimer = [ ( "O",  1, -0.067,  0.000,  1.494 ),
               ( "H1", 1,  0.816,  0.000,  1.866 ),
               ( "H2", 1,  0.069,  0.000,  0.539 ),
               ( "O",  2,  0.063,  0.000, -1.423 ),
               ( "H1", 2, -0.407, -0.760, -1.772 ),
               ( "H2", 2, -0.407,  0.760, -1.772 ) ]

def writePdb(fileName:str, atoms:list, resname:str="HOH"):
    """ Write atoms as tuples of name, residue number and coordinates in Angstrom """
    with open(fileName, "w") as pdb:
        for i, ( name, resnr, x, y, z ) in enumerate(atoms):
            pdb.write("HETATM%5d %-4s %3s A%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s\n" %
                      ( i+1, name, resname, resnr, x, y, z, name[0] ))
        pdb.write("END\n")

def waterBox(fileName:str, n:int=4, spacing:float=0.31, box:float=None):
    """
    Write a periodic box of n^3 water molecules on a grid with the spacing
    in nm, about 1 g/cm3 for 0.31 nm. The box in nm is n times the spacing
    if it is not given.
    """
    geometry = [ ( "O",  0.0,     0.0,    0.0 ),
                 ( "H1", 0.1,     0.0,    0.0 ),
                 ( "H2", -0.0333, 0.0943, 0.0 ) ]
    size = 10*( box if box else n*spacing )
    with open(fileName, "w") as pdb:
        pdb.write("CRYST1%9.3f%9.3f%9.3f  90.00  90.00  90.00 P 1           1\n" % ( size, size, size ))
        atom = 1
        res  = 1
        for i in range(n):
            for j in range(n):
                for k in range(n):
                    for name, x, y, z in geometry:
                        # Not all molecules in the same orientation
                        if ( i + j + k ) % 2 == 1:
                            x, y, z = -y, x, z
                        pdb.write("ATOM  %5d %-4s HOH A%4d    %8.3f%8.3f%8.3f  1.00  0.00           %s\n" %
                                  ( atom, name, res, 10*(i*spacing + x) + 1, 10*(j*spacing + y) + 1,
                                    10*(k*spacing + z) + 1, name[0] ))
                        atom += 1
                    res += 1
        pdb.write("END\n")

def parameter(ptype:str, value:float, unit:str="")->str:
    """ A fixed parameter of an ACT force field file """
    return ('      <parameter type="%s" unit="%s" value="%.10g" uncertainty="0" minimum="%.10g" maximum="%.10g" ntrain="1" mutability="Fixed" nonnegative="no"/>\n' %
            ( ptype, unit, value, min(value, 0), max(value, 0) ))

def interaction(itype:str, function:str, parameters:dict, rules:dict=None,
                options:dict=None, canswap:str="true")->str:
    """
    An interaction of an ACT force field file. parameters has, for each
    identifier, a dictionary from the name of a parameter to its value and
    unit, rules the combination rule of each parameter, or a tuple of the
    rule and its exponent.
    """
    text = '<interaction type="%s" function="%s" canswap="%s">\n' % ( itype, function, canswap )
    for key, value in ( options or {} ).items():
        text += '    <option key="%s" value="%s"/>\n' % ( key, value )
    for param in sorted(( rules or {} ).keys()):
        # A rule, or a rule with its exponent (GeneralizedMean)
        rule, exponent = rules[param] if isinstance(rules[param], tuple) else ( rules[param], 0 )
        text += ( '    <combinationrule parameter="%s" rule="%s">\n' % ( param, rule ) +
                  parameter("exponent", exponent) + '    </combinationrule>\n' )
    for ident, params in parameters.items():
        text += '    <parameterlist identifier="%s">\n' % ident
        for ptype in sorted(params.keys()):
            value, unit = params[ptype]
            text += parameter(ptype, value, unit)
        text += '    </parameterlist>\n'
    return text + '  </interaction>'

def editForceField(source:str, target:str, interactions:dict, added:list=None, rows:dict=None,
                   charges:dict=None):
    """
    Copy the ACT force field file source to target, with the interactions
    in the dictionary, from the type of an interaction to its new text,
    replaced, and with the texts of the interactions in added, which the
    force field does not have, added to it. The particle types in rows get
    the row given there, which matters for Slater charges, and those in
    charges the fixed charge given there, for instance to give a virtual
    site a charge.
    """
    with open(source) as inf:
        ff = inf.read()
    for ptype, row in ( rows or {} ).items():
        ff, count = re.subn(r'(<particletype identifier="%s"[^>]*>.*?<option key="row" value=")\d+(")' % re.escape(ptype),
                            lambda m: m.group(1) + str(row) + m.group(2), ff, count=1, flags=re.S)
        if count != 1:
            raise RuntimeError("No particle type %s with a row in %s" % ( ptype, source ))
    for ptype, charge in ( charges or {} ).items():
        ff, count = re.subn(r'(<particletype identifier="%s"[^>]*>(?:(?!</particletype>).)*?)\s*<parameter type="charge"[^>]*/>\n' % re.escape(ptype),
                            lambda m: m.group(1) + "\n" + parameter("charge", charge, "e"), ff, count=1, flags=re.S)
        if count != 1:
            raise RuntimeError("No particle type %s with a charge in %s" % ( ptype, source ))
    for text in added or []:
        ff, count = re.subn(r'(  <interaction type="VANDERWAALS")', lambda m: "  " + text + "\n" + m.group(1),
                            ff, count=1)
        if count != 1:
            raise RuntimeError("No Van der Waals interaction in %s" % source)
    for itype, text in interactions.items():
        # An interaction without parameters is an empty element
        ff, count = re.subn(r'<interaction type="%s"[^>]*(/>|[^/]>.*?</interaction>)' % itype,
                            lambda m: text, ff, count=1, flags=re.S)
        if count != 1:
            raise RuntimeError("No interaction %s in %s" % ( itype, source ))
    with open(target, "w") as outf:
        outf.write(ff)

def runAlexandria(alexandria:str, args:list, cwd:str):
    """ Run a program of alexandria, raise an error with its output if it fails """
    result = subprocess.run([ alexandria ] + args, cwd=cwd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError("alexandria %s failed:\n%s%s" % ( " ".join(args), result.stdout, result.stderr ))
    return result

def actEnergies(alexandria:str, ff:str, structure:str, workDir:str)->dict:
    """ The energy terms of ACT for the structure, in kJ/mol """
    jsonFile = os.path.join(workDir, "act_sp.json")
    runAlexandria(alexandria, [ "simulate", "-sp", "-ff", ff, "-f", structure, "-json", jsonFile,
                                "-g", os.path.join(workDir, "act_sp.log") ], workDir)
    with open(jsonFile) as inf:
        energies = json.load(inf)["simulate"]["Energies before"]
    return { term: value["value"] for term, value in energies.items() }

def chargeArguments(charges:list=None, chargeFile:str=None)->list:
    """
    The arguments of alexandria for the charges given for all particles,
    or for a molprop file with the monomers from which the charges of each
    compound are generated, such that all molecules of a compound have the
    same charges, as in OpenMM
    """
    args = []
    if charges is not None:
        args += [ "-qcustom", " ".join("%.10g" % q for q in charges) ]
    if chargeFile is not None:
        args += [ "-charges", chargeFile ]
    return args

def openmmFiles(alexandria:str, ff:str, structure:str, workDir:str, label:str="openmm",
                charges:list=None, chargeFile:str=None):
    """
    Let alexandria gentop write the OpenMM force field file and the
    structure with the residue and atom names of that file, with the
    charges given for all particles or from the monomers in the
    chargeFile if there are any, see chargeArguments.
    \return the names of the two files
    """
    xmlFile = os.path.join(workDir, label + ".xml")
    pdbFile = os.path.join(workDir, label + ".pdb")
    args    = [ "gentop", "-ff", ff, "-f", structure, "-openmm", xmlFile, "-c", pdbFile,
                "-g", os.path.join(workDir, label + "_gentop.log") ] + chargeArguments(charges, chargeFile)
    runAlexandria(alexandria, args, workDir)
    if not os.path.exists(xmlFile):
        raise RuntimeError("alexandria gentop did not write %s" % xmlFile)
    return xmlFile, pdbFile

def openmmSimulation(xmlFile:str, pdbFile:str, workDir:str, settings:str="", label:str="openmm"):
    """
    Set up a simulation with the interface of ACT, without cut-off. The
    settings are added to the simulation parameters, and replace those
    with the same name.
    """
    from act_openmm import ActOpenMMSim
    datFile  = os.path.join(workDir, label + ".dat")
    replaced = [ line.split("=")[0].strip() for line in settings.splitlines() if "=" in line ]
    with open(datFile, "w") as outf:
        for line in datTemplate.splitlines():
            if line.split("=")[0].strip() not in replaced:
                outf.write(line + "\n")
        outf.write(settings + "\n")
    cwd = os.getcwd()
    os.chdir(workDir)
    try:
        sim = ActOpenMMSim(pdbfile=pdbFile, datfile=datFile, xmlfile=xmlFile,
                           txtfile=os.path.join(workDir, label + ".txt"), verbose=False)
        sim.setup()
    finally:
        os.chdir(cwd)
    return sim

def openmmEnergies(sim):
    """
    The potential energy and the energy of each force of a simulation,
    in kJ/mol
    \return the potential energy and a dictionary from the name of each
    force to its energy. The reciprocal space part of the nonbonded force
    of OpenMM, which is no force by itself, is there under the name that
    the interface gives it.
    """
    import openmm.unit
    unit   = openmm.unit.kilojoule_per_mole
    def groupEnergy(group:int)->float:
        state = sim.simulation.context.getState(getEnergy=True, groups=(1 << group))
        return state.getPotentialEnergy().value_in_unit(unit)
    epot   = sim.simulation.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit)
    forces = {}
    groups = set()
    for force in sim.system.getForces():
        groups.add(force.getForceGroup())
        forces[force.getName()] = groupEnergy(force.getForceGroup())
    for group, name in ( sim.force_group or {} ).items():
        if group not in groups and name not in forces:
            forces[name] = groupEnergy(group)
    return epot, forces

def actMinimize(alexandria:str, ff:str, structure:str, workDir:str, charges:list=None,
                label:str="act_min", chargeFile:str=None)->dict:
    """
    Minimize the energy of the structure with ACT, with the charges given
    for all particles or from the monomers in the chargeFile if there are
    any, see chargeArguments.
    \return a dictionary with the energy terms before and after, in kJ/mol
    (before, after), whether the minimization converged (converged), the
    coordinates of the atoms before and after in nm (atomsBefore,
    atomsAfter), the charges of the atoms (atomCharges) and of all
    particles (charges), the number of particles (particles) and whether
    ACT computes in double precision (doublePrecision)
    """
    jsonFile = os.path.join(workDir, label + ".json")
    logFile  = os.path.join(workDir, label + ".log")
    args     = [ "minimize", "-ff", ff, "-f", structure, "-json", jsonFile,
                 "-c", os.path.join(workDir, label + ".pdb"), "-g", logFile ] + chargeArguments(charges, chargeFile)
    runAlexandria(alexandria, args, workDir)
    with open(jsonFile) as inf:
        result = json.load(inf)["minimize"]
    particles = result["molecule"]["particles"]
    atoms     = [ i for i, p in enumerate(particles) if p["particletype"] == "Atom" ]
    # The log file says with which precision ACT was built
    double    = True
    with open(logFile) as inf:
        for line in inf:
            if line.startswith("Precision:"):
                double = line.split()[1] == "double"
                break
    return { "doublePrecision": double,
             "before":      { term: value["value"] for term, value in result["Energies before"].items() },
             "after":       { term: value["value"] for term, value in result["Energies after"].items() },
             "converged":   result["converged"],
             "atomsBefore": [ result["coordinates"]["before"][i] for i in atoms ],
             "atomsAfter":  [ result["coordinates"]["after"][i] for i in atoms ],
             "atomCharges": [ particles[i]["charge"] for i in atoms ],
             "charges":     [ p["charge"] for p in particles ],
             "particles":   len(particles) }

def atomIndices(sim)->list:
    """ The particles of a simulation that are atoms, not shells or virtual sites """
    return [ atom.index for atom in sim.topology.atoms() if atom.element is not None ]

def atomPositions(sim)->list:
    """ The coordinates of the atoms of a simulation, in nm """
    import openmm.unit
    positions = sim.get_positions()
    return [ [ x.value_in_unit(openmm.unit.nanometer) for x in positions[i] ] for i in atomIndices(sim) ]

def setAtomPositions(sim, atoms:list, relax:bool=True):
    """
    Give the atoms of a simulation the coordinates in nm, in the order of
    the atoms. The virtual sites follow, and each shell is put on its atom
    and then relaxed, unless relax is False.
    """
    import openmm.unit
    indices = atomIndices(sim)
    if len(indices) != len(atoms):
        raise RuntimeError("%d atoms in OpenMM and %d coordinates" % ( len(indices), len(atoms) ))
    nm        = openmm.unit.nanometer
    positions = [ [ x.value_in_unit(nm) for x in pos ] for pos in sim.get_positions() ]
    for index, coords in zip(indices, atoms):
        positions[index] = list(coords)
    if sim.polarizable:
        # A little away from the atom, since the forces are not defined
        # at a distance of zero for all potentials
        for core, shell in sim.core_shell:
            positions[shell] = [ positions[core][0] + 1e-4, positions[core][1], positions[core][2] ]
    sim.simulation.context.setPositions(positions)
    sim.simulation.context.computeVirtualSites()
    if sim.polarizable and relax:
        sim.minimize_shells(5000)

def rmsd(atomsA:list, atomsB:list)->float:
    """
    The root mean square deviation in nm between two sets of coordinates
    after the second is superimposed on the first (Kabsch), without masses
    """
    import numpy as np
    a = np.array(atomsA, dtype=float)
    b = np.array(atomsB, dtype=float)
    if a.shape != b.shape:
        raise RuntimeError("Different numbers of atoms: %s and %s" % ( str(a.shape), str(b.shape) ))
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    if len(a) > 1:
        u, _, vt = np.linalg.svd(b.T @ a)
        d        = np.sign(np.linalg.det(u @ vt))
        rot      = u @ np.diag([ 1.0, 1.0, d ]) @ vt
        b        = b @ rot
    return math.sqrt(float(((a - b)**2).sum())/len(a))

# The forces of OpenMM, by the start of their name, that make up each of
# the energy terms that ACT reports
termForces = {
    "BONDS":              [ "HarmonicBondForce", "HARMONIC_BONDS_ENERGY", "MORSE-BONDS", "HUA-BONDS",
                            "CUBIC-BONDS", "QUARTIC-BONDS" ],
    "ANGLES":             [ "HarmonicAngleForce", "CustomAngleForce", "UREY_BRADLEY_ANGLES",
                            "CROSS_BOND_ANGLES" ],
    "LINEAR_ANGLES":      [ "LINEAR_ANGLES" ],
    "PROPER_DIHEDRALS":   [ "RBTorsionForce", "PeriodicTorsionForce" ],
    "IMPROPER_DIHEDRALS": [ "CustomTorsionForce" ],
}
# All that is not bonded, Van der Waals, electrostatics, polarization and
# their corrections, is compared as one sum, NONBONDED: ACT and OpenMM
# divide these in different ways, for instance the energy of the shells.

def compareTerms(act:dict, forces:dict)->dict:
    """
    Compare the energy terms of ACT with the forces of OpenMM.
    \return for each term of ACT, and for NONBONDED, the energy in ACT
    and that in OpenMM
    """
    result = {}
    used   = set()
    for term, names in termForces.items():
        mine = [ name for name in forces if any(name.startswith(start) for start in names) ]
        used.update(mine)
        if mine or act.get(term, 0) != 0:
            result[term] = ( act.get(term, 0), sum(forces[name] for name in mine) )
    result["NONBONDED"] = ( act["EPOT"] - sum(act.get(term, 0) for term in termForces),
                            sum(energy for name, energy in forces.items() if name not in used) )
    return result

def potentialEnergy(sim)->float:
    """ The potential energy of a simulation in kJ/mol """
    import openmm.unit
    state = sim.simulation.context.getState(getEnergy=True)
    return state.getPotentialEnergy().value_in_unit(openmm.unit.kilojoule_per_mole)

def compare(alexandria:str, ff:str, structure:str, workDir:str, charges:list=None,
            settings:str="", minimize:bool=True, maxIter:int=0, chargeScale:float=1.0,
            chargeFile:str=None)->dict:
    """
    Compute the energy of a structure with ACT and with OpenMM at the same
    coordinates and, if minimize, minimize the energy with both, starting
    from that structure. The charges are given for all particles, or
    generated from the monomers in the chargeFile, see chargeArguments.
    Without either ACT generates the charges of each molecule from its
    structure, whereas OpenMM has one set of charges for each compound,
    those of its first molecule, see
    https://github.com/AlexandriaChemistry/ACT/issues/1721
    \return a dictionary with pairs of the value of ACT and that of OpenMM
    - single: the potential energy of the structure,
    - terms: its energy terms, see compareTerms,
    - atActMinimum: the potential energy at the minimum that ACT found,
    - minimum: the potential energy at the minimum of each program,
    and with
    - rmsd: the deviation in nm between the two minima,
    - chargeDifference: the largest difference between the charge of an
      atom in OpenMM and that in ACT times chargeScale (the charges for
      OpenMM include the relative dielectric constant of the force field),
    - forces: the energy of each force of OpenMM for the structure,
    - act: the result of actMinimize
    """
    act     = actMinimize(alexandria, ff, structure, workDir, charges, chargeFile=chargeFile)
    xmlFile, pdbFile = openmmFiles(alexandria, ff, structure, workDir, charges=charges, chargeFile=chargeFile)
    sim     = openmmSimulation(xmlFile, pdbFile, workDir, settings)
    try:
        setAtomPositions(sim, act["atomsBefore"])
        epot, forces = openmmEnergies(sim)
        indices = atomIndices(sim)
        result  = { "act":    act,
                    "forces": forces,
                    "single": ( act["before"]["EPOT"], epot ),
                    "terms":  compareTerms(act["before"], forces),
                    "chargeDifference": max(abs(chargeScale*act["atomCharges"][k] - sim.charges[index])
                                            for k, index in enumerate(indices)) }
        if minimize:
            setAtomPositions(sim, act["atomsAfter"])
            result["atActMinimum"] = ( act["after"]["EPOT"], potentialEnergy(sim) )
            # Atoms and shells together, from the start structure
            setAtomPositions(sim, act["atomsBefore"])
            sim.simulation.minimizeEnergy(tolerance=1e-6, maxIterations=maxIter)
            result["minimum"] = ( act["after"]["EPOT"], potentialEnergy(sim) )
            result["rmsd"]    = rmsd(act["atomsAfter"], atomPositions(sim))
    finally:
        sim.txt.close()
    return result

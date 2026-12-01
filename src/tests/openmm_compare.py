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
Helpers to compare the energy of a structure in ACT with that in OpenMM,
computed with the OpenMM force field file that alexandria gentop writes and
the interface in act_openmm.py. Used by test_openmm_energies.py, see
https://github.com/AlexandriaChemistry/ACT/issues/1710
"""

import json, os, re, subprocess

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
"""

# Two water molecules, residue number and coordinates in Angstrom
waterDimer = [ ( "O",  1, -0.067,  0.000,  1.494 ),
               ( "H1", 1,  0.816,  0.000,  1.866 ),
               ( "H2", 1,  0.069,  0.000,  0.539 ),
               ( "O",  2,  0.063,  0.000, -1.423 ),
               ( "H1", 2, -0.407, -0.760, -1.772 ),
               ( "H2", 2, -0.407,  0.760, -1.772 ) ]

def writePdb(fileName:str, atoms:list):
    """ Write atoms as tuples of name, residue number and coordinates """
    with open(fileName, "w") as pdb:
        for i, ( name, resnr, x, y, z ) in enumerate(atoms):
            pdb.write("HETATM%5d %-4s HOH A%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s\n" %
                      ( i+1, name, resnr, x, y, z, name[0] ))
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
    unit, rules the combination rule of each parameter.
    """
    text = '<interaction type="%s" function="%s" canswap="%s">\n' % ( itype, function, canswap )
    for key, value in ( options or {} ).items():
        text += '    <option key="%s" value="%s"/>\n' % ( key, value )
    for param in sorted(( rules or {} ).keys()):
        text += '    <combinationrule parameter="%s" rule="%s"/>\n' % ( param, rules[param] )
    for ident, params in parameters.items():
        text += '    <parameterlist identifier="%s">\n' % ident
        for ptype in sorted(params.keys()):
            value, unit = params[ptype]
            text += parameter(ptype, value, unit)
        text += '    </parameterlist>\n'
    return text + '  </interaction>'

def editForceField(source:str, target:str, interactions:dict):
    """
    Copy the ACT force field file source to target, with the interactions
    in the dictionary, from the type of an interaction to its new text,
    replaced.
    """
    with open(source) as inf:
        ff = inf.read()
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

def openmmFiles(alexandria:str, ff:str, structure:str, workDir:str, label:str="openmm"):
    """
    Let alexandria gentop write the OpenMM force field file and the
    structure with the residue and atom names of that file.
    \return the names of the two files
    """
    xmlFile = os.path.join(workDir, label + ".xml")
    pdbFile = os.path.join(workDir, label + ".pdb")
    runAlexandria(alexandria, [ "gentop", "-ff", ff, "-f", structure, "-openmm", xmlFile, "-c", pdbFile,
                                "-g", os.path.join(workDir, label + "_gentop.log") ], workDir)
    if not os.path.exists(xmlFile):
        raise RuntimeError("alexandria gentop did not write %s" % xmlFile)
    return xmlFile, pdbFile

def openmmSimulation(xmlFile:str, pdbFile:str, workDir:str, settings:str="", label:str="openmm"):
    """
    Set up a simulation with the interface of ACT, without cut-off. The
    settings are added to the simulation parameters.
    """
    from act_openmm import ActOpenMMSim
    datFile = os.path.join(workDir, label + ".dat")
    with open(datFile, "w") as outf:
        outf.write(datTemplate + settings + "\n")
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
    force to its energy
    """
    import openmm.unit
    unit   = openmm.unit.kilojoule_per_mole
    epot   = sim.simulation.context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit)
    forces = {}
    for force in sim.system.getForces():
        state = sim.simulation.context.getState(getEnergy=True, groups=(1 << force.getForceGroup()))
        forces[force.getName()] = state.getPotentialEnergy().value_in_unit(unit)
    return epot, forces

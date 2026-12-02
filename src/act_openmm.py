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
# OpenMM python example script for running Alexandria force fields
# in OpenMM using a user-selected integrator.
# This script implements a modified Buckingham potential with
# Hogervorst combination rules and Gaussian distributed charges
# for the nonbonded interactions.
# A Morse or Cubic potential is used for the bonded interactions.
############################################################
#              PROCEED AT YOUR OWN RISK.                   #
############################################################
# Author: Marie-Madeleine Walz, David van der Spoel Group,
# Department of Cell and Molecular Biology, Uppsala University, Sweden.
# marie-madeleine.walz@icm.uu.se
############################################################

from openmm import *
from openmm.app import *
from openmm.unit import *
# After the lines above, which define another openmm
import openmm
from openmm import unit
import numpy as np
import argparse, copy, inspect, math, sys, shutil
from actutils import alexandria_program
from enum import Enum

# For the correction of particle mesh Ewald for excluded pairs. The
# Coulomb interaction itself is in the force field file.
ONE_4PI_EPS0 = 138.93545758

# The format of the OpenMM force field files of alexandria gentop that this
# interface reads, ActOpenMMFormat in the file (openMMFormat in
# openmm_xml.h of ACT).
openMMFormat = 3

# The global parameters of the electrostatics in the force field file that
# are set here, see add_custom_forces
ewaldAlpha = "act_ewald_alpha"
rfShift    = "act_rf_shift"
# The dispersion coefficient of a particle or a pair of particles for LJPME,
# with a name that no parameter of a potential has
dispersionC6 = "act_c6"
# The kind of a particle and the shift of the potential of a pair of kinds at
# the cut-off, with LJPME
dispersionKind  = "act_kind"
dispersionShift = "act_shift"
# The constant of the correction for the pairs beyond the cut-off, with LJPME
dispersionResidual = "act_ljpme_residual"

def checkFormat(xmlfile:str):
    """
    Stop if an OpenMM force field file with custom nonbonded forces of ACT
    is not in the format that this interface reads. Files without such
    forces, which OpenMM computes by itself, are read whatever their format.
    """
    import xml.etree.ElementTree as ET
    root   = ET.parse(xmlfile).getroot()
    found  = root.findtext("Info/ActOpenMMFormat")
    custom = any(parameter.get("name", "").startswith("pot-")
                 for force in root.iter("CustomNonbondedForce")
                 for parameter in force.iter("GlobalParameter"))
    try:
        number = int(found) if found is not None else None
    except ValueError:
        sys.exit("Incorrect ActOpenMMFormat '%s' in %s" % ( found, xmlfile ))
    if number is not None and number > openMMFormat:
        sys.exit("The OpenMM force field file %s has format %d, made by a newer version of alexandria than this interface, which reads format %d. Please update ACT-utilities." %
                 ( xmlfile, number, openMMFormat ))
    if custom and number != openMMFormat:
        sys.exit("The OpenMM force field file %s has %s, this interface reads format %d. Please make the file again with alexandria gentop -openmm of the same version as ACT-utilities." %
                 ( xmlfile, "format %d" % number if number is not None else "no format (made by an older version of alexandria)",
                   openMMFormat ))

def loadResidueBonds(xmlfile:str):
    """
    Tell OpenMM the bonds of the residues in an OpenMM force field file
    made by alexandria gentop, such that it finds the bonds in a PDB file
    from the residue and atom names, also without CONECT records.
    """
    import io
    import xml.etree.ElementTree as ET
    # OpenMM renames some residues when reading a PDB file, such as SPC
    # to HOH since OpenMM 8.6, then the bonds below are not used.
    PDBFile._loadNameReplacementTables()
    definitions = ET.Element("Residues")
    for residue in ET.parse(xmlfile).getroot().iter("Residue"):
        if residue.get("name") in PDBFile._residueNameReplacements:
            sys.stderr.write("WARNING: OpenMM knows residue %s in %s, therefore it cannot find its bonds from the atom names. Please choose another name with alexandria gentop -resnames.\n" %
                             ( residue.get("name"), xmlfile ))
        rdef = ET.SubElement(definitions, "Residue", name=residue.get("name"))
        for bond in residue.iter("Bond"):
            ET.SubElement(rdef, "Bond", { "from": bond.get("atomName1"),
                                          "to":   bond.get("atomName2") })
    Topology.loadBondDefinitions(io.BytesIO(ET.tostring(definitions)))

# The Van der Waals potentials of an OpenMM force field file of alexandria
# gentop that this interface knows. The energy expressions, with the
# combination rules, are in the file. The dispersionTail is whether the
# potential decays as a power of the distance, such that the long range
# correction of OpenMM, which integrates it beyond the cut-off, applies, see
# useLongRangeCorrection.
VdWDict = {
    'LJ8_6':                  { "dispersionTail": True },
    'LJ12_6':                 { "dispersionTail": True },
    'LJ12_6_4':               { "dispersionTail": True },
    'LJ14_7':                 { "dispersionTail": True },
    'WANG_BUCKINGHAM':        { "dispersionTail": True },
    'GENERALIZED_BUCKINGHAM': { "dispersionTail": True },
    'BUCKINGHAM':             { "dispersionTail": True },
    'TT2b':                   { "dispersionTail": True },
    'SLATER_ISA_TT':          { "dispersionTail": True }
}

class qDist(Enum):
    Point = 1
    Gaussian = 2
    Slater = 3

qdistDict = { 'POINT': qDist.Point, 'GAUSSIAN': qDist.Gaussian, 'SLATER': qDist.Slater }

dictQdist = {}
for key in qdistDict:
    dictQdist[qdistDict[key]] = key

# The corrections of Van der Waals and induction, forces that are used as
# they are in the file
SpecialDict = { "BORN_MAYER": 0, "MACDANIEL_SCHMIDT": 0 }

nbmethod = {
    'LJPME':          LJPME,
    'PME':            PME,
    'Ewald':          Ewald,
    'CutoffPeriodic': CutoffPeriodic,
    'NoCutoff':       NoCutoff
    }

constrmethod = {
    'AllBonds': AllBonds,
    'HBonds':   HBonds,
    'HAngles':  HAngles,
    'None':     None
    }

def select(x, y, z):
    return y if x else z

def count_atoms(topology, allpart:bool)->int:
    # First count real atoms
    natom = 0
    for res in topology.residues():
        for atom in res.atoms():
            if atom.element or allpart:
                natom += 1
    return natom

def write_sdf(outf, topology, positions, ffcharge, bonds, my_shell, allpart = False):
    # Warning: This code is likely very fragile.
    outf.write("Generated by ACT OpenMM Interface.\n")
    outf.write("  Coordinates and charge information.\n")
    outf.write("WARNING: The content of this file should be carefully checked.\n")

    natom = count_atoms(topology, allpart)
    outf.write("%3d%3d  0  0  0  0  0  0  0  0999 V2000\n" % ( natom, len(bonds) ))
    myunit = unit.angstrom
    charges = []
    count   = 1
    remap   = {}
    for res in topology.residues():
        for atom in res.atoms():
            i = atom.index
            remap[i] = count
            if atom.element or allpart:
                outf.write("%10.4f%10.4f%10.4f" %
                           ( positions[i][0].value_in_unit(myunit),
                             positions[i][1].value_in_unit(myunit),
                             positions[i][2].value_in_unit(myunit) ))
                nnn = 0
                # Funky way to check for formal charge.
                qqq = ffcharge[i]
                if my_shell and i in my_shell:
                    qqq += ffcharge[my_shell[i]]
                # Have to prevent rounding of numbers in the wrong direction
                qqq = int(round(qqq))
                if 0 != qqq:
                    bonded = False
                    for n in bonds:
                        if i == n[0] or i == n[1]:
                            bonded = True
                    if not bonded:
                        charges.append( { "count": count, "q": qqq } )
                        if qqq > 0:
                            nnn = 3
                        else:
                            nnn = 5
                symbol = "VS"
                if atom.element:
                    symbol = atom.element.symbol
                outf.write("%3s%3d%3d  0  0  0  0  0  0  0  0  0  0\n" %
                           ( symbol, 0, nnn ))
                count += 1
    for b in bonds:
        # Assume bond order 1
        order = 1
        outf.write("%3d%3d%3d  0  0  0  0\n" % ( remap[b[0]], remap[b[1]], order ))

    if len(charges) > 0:
        outf.write("M  CHG%3d" % len(charges))
        for q in charges:
            outf.write("%4d%4d" % ( q["count"], q["q"] ))
        outf.write("\n")
    outf.write("M  END\n")
    outf.write("$$$\n")

def write_xyz(outf, topology, positions):
    natom = count_atoms(topology, False)
    outf.write("%5d\n" % natom)
    outf.write("Coordinates\n")
    myunit = unit.angstrom
    for res in topology.residues():
        for atom in res.atoms():
            i = atom.index
            if atom.element:
                outf.write("%5s %15.10f  %15.10f  %15.10f\n" %
                           ( atom.element.symbol,
                             positions[i][0].value_in_unit(myunit),
                             positions[i][1].value_in_unit(myunit),
                             positions[i][2].value_in_unit(myunit) ))

class SimParams:

    def __init__(self, filename:str) -> None:
        self.filename = filename
        self.params   = {}
        with open(filename, 'r') as inFileStream:
            for line in inFileStream:
                line_no_comment = line.split('#')[0]
                try:
                    key, value       = [v.strip() for v in line_no_comment.split('=')]
                    self.params[key] = value
                except:
                    continue

    def setText(self, txt):
        self.txt = txt

    def getFloat(self, key:str, default=0) -> float:
        if key in self.params and len(self.params[key]) > 0:
            try:
                if self.params[key].find("*") > 0:
                    words = self.params[key].split("*")
                elif self.params[key].find("/") > 0:
                    words = self.params[key].split("/")
                else:
                    words = [ self.params[key] ]
                value = float(words[0])
            except ValueError:
                sys.exit("Incorrect float value '%s' for key '%s' in %s" % ( words[0], key, self.filename ))
            self.txt.write(f"Using value {value} for {key}\n")
            return value
        else:
            self.txt.write("Unknown or empty key '%s' in %s, using default value = %g\n" % ( key, self.filename, default ))
            return default

    def getInt(self, key:str, default:int=0) -> int:
        if key in self.params and len(self.params[key]) > 0:
            try:
                words = self.params[key].split("*")
                value = int(words[0])
            except ValueError:
                sys.exit("Incorrect integer value '%s' for key '%s' in %s" % ( words[0], key, self.filename ))
            self.txt.write(f"Using value {value} for {key}\n")
            return value
        else:
            self.txt.write("Unknown or empty key '%s' in %s, using default value = %d\n" % ( key, self.filename, default ))
            return default

    def getStr(self, key:str, default:str="") -> str:
        if key in self.params and len(self.params[key]) > 0:
            self.txt.write(f"Using value {self.params[key]} for {key}\n")
            return self.params[key]
        else:
            self.txt.write("Unknown or empty key '%s' in %s, using default value = '%s'\n" % ( key, self.filename, default ))
            return default

    def getBool(self, key:str, default:bool=False) -> bool:
        if key in self.params and len(self.params[key]) > 0:
            value = self.params[key] in [ "True", "true" ]
            self.txt.write(f"Using value {value} for {key}\n")
            return value
        else:
            self.txt.write("Unknown or empty key '%s' in %s, using default value = '%s'\n" % ( key, self.filename, str(default) ))
            return default

class ActForce:
    def __init__(self, fcname:str, fgnumber:int):
        self.fcname = fcname
        self.fgnumber = fgnumber

class ActOpenMMSim:
    def __init__(self, pdbfile: str,         datfile: str,                  actfile: str=None,
                       xmlfile: str=None,    enefile: str='energy.csv',     txtfile: str='output.txt',
                       chkfile: str=None,    pdbtraj: str='trajectory.pdb', xtctraj: str='trajectory.xtc',
                       emonomer: float=None, debug:   bool=False,           verbose: bool=False):
        self.chkfile     = chkfile
        self.enefile     = enefile
        self.txtfile     = txtfile
        self.xtctraj     = xtctraj
        self.pdbtraj     = pdbtraj
        self.emonomer    = emonomer
        self.nexcl       = None
        self.txt         = None
        self.debug       = debug
        if self.debug:
            self.verbose = True
        else:
            self.verbose = verbose
        # Check whether .pdb file is valid
        if not os.path.exists(pdbfile):
            sys.exit("Error: pdb file %s does not exist" % pdbfile)
        else:
            self.pdbfile = pdbfile
        # Check whether .dat file is valid
        if not os.path.exists(datfile):
            sys.exit("Error: parameter file %s does not exist" % datfile)
        else:
            self.datfile = datfile
        # ACT force field gets precedence over .xml
        if actfile != None: # only met when ACT is provided
            if not os.path.exists(actfile):
                sys.exit("Error: ACT force field file %s does not exist" % actfile)
            else:
                self.actfile = actfile
                self.xmlfile = None    # to prevent assignment of .xml if ACT exists
        elif xmlfile != None: # only met when .xml is provided and ACT
            if not os.path.exists(xmlfile):
                sys.exit("Error: OpenMM force field file %s does not exist" % xmlfile)
            else:
                self.actfile = actfile # is None
                self.xmlfile = xmlfile
        else:
            sys.exit("Please pass an ACT (actfile) or OpenMM force field file (xmlfile) using the optional arguments")
        self.sim_params  = SimParams(self.datfile)
        # Open log file and pass it on.
        self.txt = open(self.txtfile, "w")
        self.sim_params.setText(self.txt)
        if "useLongRangeCorrection" in self.sim_params.params:
            msg = ("WARNING: useLongRangeCorrection in %s is ignored, please use useDispersionCorrection, which applies to all van der Waals potentials.\n" % self.datfile)
            self.txt.write(msg)
            sys.stderr.write(msg)
        # Default is 12-6 + Point charges, the force field file tells
        # whether it is something else, see init_forces.
        self.qdist = dictQdist[qDist.Point]
        self.vdw   = 'LJ12_6'
        # Whether the user asks for the forces of OpenMM itself, which is
        # only possible if the force field file has no custom forces for
        # Van der Waals and electrostatics, see init_forces.
        self.useOpenMMForce = self.sim_params.getBool("useOpenMMForce", False)
        self.force_group = None
        self.txt_header()
        self.gen_ff()

    def close(self):
        """ Close the log file, which may be done more than once. """
        txt = getattr(self, "txt", None)
        if None != txt and not txt.closed:
            txt.close()

    def __del__(self):
        # The log file is closed in all cases, also if the interface stopped
        # with an error, and not only if verbose.
        self.close()
        if getattr(self, "verbose", False):
            if None != self.txt:
                print("Please check output in %s" % self.txtfile )
            print("Energies are in %s" % self.enefile )
            if None != self.xtctraj:
                print("XTC trajectory is in %s" % self.xtctraj )
            if None != self.pdbtraj:
                print("PDB trajectory in %s" % self.pdbtraj )

    def txt_header(self):
        self.txt.write("Starting OpenMM calculation using the ActOpenMMSim interface.\n")
        self.txt.write("input pdbfile:         %s\n" % self.pdbfile)
        self.txt.write("simulation parameters: %s\n" % self.datfile)
        if self.useOpenMMForce:
            self.txt.write("Will use native OpenMM force routines.\n")
        self.txt.flush()

    def gen_ff(self):
        if None != self.xmlfile:
            checkFormat(self.xmlfile)
            self.forcefield  = ForceField(self.xmlfile)
            loadResidueBonds(self.xmlfile)
            self.txt.write("force field            %s\n" % self.xmlfile)
        elif None != self.actfile:
            # Run alexandria gentop, but first check whether we have alexandria
            alexandria = alexandria_program()
            if None == shutil.which(alexandria):
                sys.exit("You provided an ACT force field file, but the alexandria program is not in your PATH")
            self.xmloutfile = "act.xml"
            if os.path.exists(self.xmloutfile):
                if self.verbose:
                    self.txt.write("Removing existing OpenMM force field file %s\n" % self.xmloutfile)
                os.unlink(self.xmloutfile)
            mycmd = ("%s gentop -ff %s -f %s -openmm %s" % ( alexandria, self.actfile,
                                                                     self.pdbfile,
                                                                     self.xmloutfile ))
            os.system(mycmd)
            if not os.path.exists(self.xmloutfile):
                sys.exit("Failed running '%s'" % mycmd)
            self.txt.write("Succesfully generated an OpenMM force field file %s from ACT force field %s\n" % (self.xmloutfile, self.actfile))
            checkFormat(self.xmloutfile)
            self.forcefield = ForceField(self.xmloutfile)
            loadResidueBonds(self.xmloutfile)
        # The PDB file is read after the bonds of the residues are known
        self.pdb         = PDBFile(self.pdbfile)
        self.polarizable = any(isinstance(generator, openmm.app.forcefield.DrudeGenerator) for generator in self.forcefield.getGenerators())
        self.txt.write("polarizable:           %s\n" % self.polarizable)

    def xmlOutFile(self):
        return self.xmloutfile

    def get_value(self, parameter):
        if hasattr(parameter, "_value"): # if OpenMM quantity
            return parameter._value
        else:
            return parameter

    def init_force_groups(self)->int:
        """
        Give each force a force group of its own, such that the energy of
        each can be reported, also of forces with the same name.
        """
        self.force_group = {}
        self.fgnumber    = {}
        self.count_forces("Init force group")
        for number, force in enumerate(self.system.getForces()):
            fcname = force.getName()
            force.setForceGroup(number)
            self.force_group[number] = fcname
            self.fgnumber[fcname]    = number
        if self.verbose:
            for force in self.system.getForces():
                self.txt.write("System: %s group %d\n" % ( force.getName(), force.getForceGroup()))
        return len(self.force_group.keys())

    def add_force_group(self, force, newfg:bool):
        if None == self.force_group:
            new_fgnumber = self.init_force_groups()
        else:
            last_group = -1
            for nf in self.fgnumber.keys():
                last_group = max(self.fgnumber[nf], last_group)
            new_fgnumber = last_group
        fcname   = force.getName()
        fgnumber = force.getForceGroup()
        if force == self.nonbondedforce and self.nonbondedMethod != NoCutoff:
            # Remove direct space nonbondeds and add them to the local book-keeping
            if force.getIncludeDirectSpace():
                directname = fcname + ' (direct space)'
                self.force_group[fgnumber] = directname
                self.fgnumber[directname]  = fgnumber
                force.setName(directname)
                self.txt.write("Added force group %d %s\n" % ( fgnumber, force.getName()))
            # Now for the PME part
            ### three body dispersion has no reciprocal space
            if fcname != "CustomManyParticleForce":
                new_fgnumber += 1
                recipname = fcname + ' (reciprocal space)'
                self.force_group[new_fgnumber] = recipname
                self.fgnumber[recipname]       = new_fgnumber
                force.setReciprocalSpaceForceGroup(new_fgnumber)
                self.txt.write("Added force group %d %s\n" % ( new_fgnumber, recipname))
        elif newfg:
            new_fgnumber += 1
            self.force_group[new_fgnumber] = fcname
            self.fgnumber[fcname]          = new_fgnumber
            force.setForceGroup(new_fgnumber)
            self.txt.write("Added force group %d %s\n" % ( new_fgnumber, force.getName()))
        else:
            if fgnumber in self.force_group:
                # Update the name just in case
                self.force_group[fgnumber] = fcname


    def del_force(self, force, nonbond:bool=False):
        if None == force:
            return
        fcname   = force.getName()
        fgnumber = force.getForceGroup()
        if self.verbose:
            self.txt.write('Will try to delete force %s group %d\n' % (fcname, fgnumber))
        if not nonbond:
            # Find the index belonging to the force to be deleted
            # rather than using the force group number.
            iforce = -1
            index  = 0
            for force in self.system.getForces():
                if force.getName() == fcname:
                    iforce = index
                    break
                index += 1
            if -1 != iforce:
                self.system.removeForce(iforce)
                if fcname in self.fgnumber:
                    del self.fgnumber[fcname]
                if fgnumber in self.force_group:
                    del self.force_group[fgnumber]
                self.count_forces("Deleted force group %d %s index %d" % ( fgnumber, fcname, iforce ))

    def count_forces(self, label:str):
        if self.verbose:
            self.txt.write("%s: there are %d forces\n"  % (label, len(self.system.getForces())))
        if self.debug:
            for force in self.system.getForces():
                num = 0
                for interaction in ['Particle', 'Bond', 'Angle', 'Torsion']: # more could be added if necessary
                    get_num = getattr(force, f'getNum{interaction}s', None)
                    if get_num:
                        num = get_num()
                self.txt.write("DBG: fcname %s fgnumber %d N = %d\n" % ( force.getName(), force.getForceGroup(), num))

    def nmol(self)->int:
        return self.topology.getNumResidues()

    def temperature(self)->float:
        return self.temperature_c

    def set_monomer_energy(self, emonomer:float):
        self.emonomer = emonomer

    def set_params(self):
        # SET SIMULATION PARAMETERS
        ################################################
        self.dt                 = self.sim_params.getFloat('dt')
        self.equilibrationSteps = self.sim_params.getInt('equilibrationSteps')
        self.minimizationSteps  = self.sim_params.getInt('minimizationSteps', 1000)
        self.steps              = self.sim_params.getInt('steps')
        self.nonbondedMethod           = nbmethod[self.sim_params.getStr('nonbondedMethod')]
        self.nonbondedCutoff           = self.sim_params.getFloat('nonbondedCutoff')
        self.AndersenCollFreq          = self.sim_params.getFloat('AndersenCollisionFrequency', 0.1)
        self.maxDrudeDist              = self.sim_params.getFloat('maxDrudeDistance', 0.02)
        self.useAndersenThermostat     = self.sim_params.getBool('useAndersenThermostat')
        self.temperature_c             = self.sim_params.getFloat('temperature_c')
        self.useMonteCarloBarostat     = self.sim_params.getBool('useMonteCarloBarostat')
        self.useMonteCarloAnisotropicBarostat = self.sim_params.getBool('useMonteCarloAnisotropicBarostat')
        if self.useMonteCarloAnisotropicBarostat:
            self.scaleX             = self.sim_params.getBool('scaleX')
            self.scaleY             = self.sim_params.getBool('scaleY')
            self.scaleZ             = self.sim_params.getBool('scaleZ')
            self.pressX             = self.sim_params.getFloat('pressX')
            self.pressY             = self.sim_params.getFloat('pressY')
            self.pressZ             = self.sim_params.getFloat('pressZ')
            self.pressvec           = [self.pressX,self.pressY,self.pressZ]
        self.constraints            = constrmethod[self.sim_params.getStr('constraints', 'None')]
        self.rigidWater             = self.sim_params.getBool('rigidWater')
        self.constraintTolerance    = self.sim_params.getFloat('constraintTolerance')

    def start_output(self):
        # Do not initialize energy file, unless necessary
        save = self.sim_params.getInt('saveEnergy')
        self.dataReporter = None
        if save > 0 and self.steps >= save:
            self.txt.write(f"Simulation data will be stored in CSV every {save} steps in {self.enefile}.\n")
            self.dataReporter = StateDataReporter(self.enefile, save,
                                                  totalSteps      = self.steps,
                                                  step            = self.sim_params.getBool('outStep'),
                                                  time            = self.sim_params.getBool('outTime'),
                                                  speed           = self.sim_params.getBool('outSpeed', False),
                                                  progress        = self.sim_params.getBool('outProgress', False),
                                                  potentialEnergy = self.sim_params.getBool('outPotentialEnergy'),
                                                  kineticEnergy   = self.sim_params.getBool('outKineticEnergy'),
                                                  temperature     = self.sim_params.getBool('outTemperature'),
                                                  volume          = self.sim_params.getBool('outVolume', False),
                                                  density         = self.sim_params.getBool('outDensity'),
                                                  separator       = self.sim_params.getStr('outSeparator'))
        else:
            self.txt.write("Simulation data will not be stored in CSV (save set to 0 or exceeding number of steps).\n")
            self.enefile = None

        # Do not initialize PDB file, unless necessary
        save = self.sim_params.getInt('savePdb')
        self.pdbReporter = None
        if save > 0 and self.steps >= save:
            self.txt.write(f"Coordinates will be stored in PDB every {save} steps in {self.pdbtraj}.\n")
            self.pdbReporter = PDBReporter(self.pdbtraj, save)
        else:
            self.txt.write(f"Coordinates will not be stored in PDB (save set to 0 or exceeding number of steps).\n")
            self.pdbtraj = None

        # Do not initialize XTC file, unless necessary
        save = self.sim_params.getInt('saveXtc')
        self.xtcReporter = None
        if save > 0 and self.steps >= save:
            self.txt.write(f"Coordinates will be stored in XTC every {save} steps in {self.xtctraj}.\n")
            self.xtcReporter = XTCReporter(self.xtctraj, save)
        else:
            self.txt.write(f"Coordinates will not be stored in XTC (save set to 0 or exceeding number of steps).\n")
            self.xtctraj = None

        # Do not initialize CHK file, unless necessary
        save = self.sim_params.getInt('saveChk')
        self.chkReporter = None
        if save > 0 and self.steps >= save:
            if self.chkfile is not None:
                self.txt.write(f"Checkpoints will be stored in CHK every {save} steps in {self.chkfile}.\n")
                self.chkReporter = CheckpointReporter(self.chkfile, save)
            else:
                self.txt.write("Checkpoints will not be stored in CHK (no file provided).\n")
                #self.chkfile = None # <- already None
        else:
            self.txt.write("Checkpoints will not be stored in CHK (save set to 0 or exceeding number of steps).\n")
            self.chkfile = None

    def get_parameter_indices(self):
        # read parameter order from OpenMM XML file
        self.parameter_indices = {}
        for force in self.system.getForces():
            fname = force.getName()
            for interaction in ['Particle', 'Bond', 'Angle', 'Torsion']: # more could be added if necessary
                get_param_name = getattr(force, f'getPer{interaction}ParameterName', None)
                get_num_params = getattr(force, f'getNumPer{interaction}Parameters', None)
                if get_param_name and get_num_params:
                    self.parameter_indices[fname] = {get_param_name(index): index for index in range(get_num_params())}
                elif hasattr(force, f'set{interaction}Parameters'):
                    param_names = [p.name for p in inspect.signature(getattr(force, f'set{interaction}Parameters')).parameters.values() if p.name != 'index']
                    self.parameter_indices[fname] = {pname: p for p, pname in enumerate(param_names)}
            if fname in self.parameter_indices and self.verbose:
                self.txt.write("parameter_indices[%s] = %s\n" % ( fname, str(self.parameter_indices[fname])))

    def make_system(self):
        # TOPOLOGY
        ################################################
        topology  = self.pdb.topology
        positions = self.pdb.positions
        self.modeller  = Modeller(topology, positions)
        self.modeller.addExtraParticles(self.forcefield)
        self.topology  = self.modeller.topology
        self.positions = self.modeller.positions
        if self.verbose:
            self.txt.write("There are %d particles.\n" % len(self.positions))
        myDrudeMass    = self.sim_params.getFloat('drudeMass', 0.1)
        # Document where this constant comes from
        self.EwaldErrorTolerance = self.sim_params.getFloat('ewaldErrorTolerance', 1e-4)
        self.alphaPME = math.sqrt(-math.log(self.EwaldErrorTolerance*2))/self.nonbondedCutoff
        if self.verbose:
            self.txt.write("alphaPME = %g (1/nm)\n" % ( self.alphaPME ) )
        rmcom           = True
        if self.nonbondedMethod == NoCutoff:
            rmcom = False
        if self.verbose and not self.rigidWater:
            self.txt.write("Using flexible water (if present).\n")
        if self.polarizable:
            self.system = self.forcefield.createSystem(self.topology,
                                                       nonbondedMethod=self.nonbondedMethod,
                                                       nonbondedCutoff=self.nonbondedCutoff,
                                                       removeCMMotion=rmcom,
                                                       ewaldErrorTolerance=self.EwaldErrorTolerance,
                                                       constraints=self.constraints,
                                                       rigidWater=self.rigidWater,
                                                       drudeMass=myDrudeMass*unit.amu)
            # reposition shells
            self.update_positions()
            if self.verbose:
                self.txt.write("The force field is polarizable and the drude mass is %g.\nMake sure it is consistent with your force field file.\n" % myDrudeMass)
        else:
            self.system = self.forcefield.createSystem(self.topology,
                                                       nonbondedMethod=self.nonbondedMethod,
                                                       nonbondedCutoff=self.nonbondedCutoff,
                                                       removeCMMotion=rmcom,
                                                       ewaldErrorTolerance=self.EwaldErrorTolerance,
                                                       constraints=self.constraints,
                                                       rigidWater=self.rigidWater)
            if self.verbose:
                self.txt.write("The force field is NOT polarizable.\n")
        self.count_forces("Initial")

    def find_shells_cores(self, drudeforce):
        self.cores = []
        self.shells = []
        self.core_shell = []
        self.my_core  = {}
        self.my_shell = {}
        for index in range(drudeforce.getNumParticles()):
            [particle, particle1, _, _, _, _, _, _, _] = drudeforce.getParticleParameters(index)
            self.shells.append(particle) # particle  = shell
            self.cores.append(particle1) # particle1 = core
            self.my_core[particle] = particle1
            self.my_shell[particle1] = particle
            self.core_shell.append(( particle1, particle ))
        if self.debug:
            # Checking correct atom/shell pairing
            self.txt.write(f"cores      {self.cores}\n")
            self.txt.write(f"shells     {self.shells}\n")
            self.txt.write(f"core_shell {self.core_shell}\n")
            self.txt.write("########################\n")

    # CODE FOR ALEXANDRIA NONBONDED FORCES
    ################################################
    def add_customnb(self, force):
        """
        Find out what a custom nonbonded force of the force field file is
        from the names of its global parameters, which alexandria gentop
        writes: pot- with the potential and nexcl, the number of
        exclusions. The force gets a name and is used as it is, with the
        energy expression of the file, which has the combination rules of
        the force field.
        """
        potname = None
        kind    = None
        for i in range(force.getNumGlobalParameters()):
            param = force.getGlobalParameterName(i)
            value = force.getGlobalParameterDefaultValue(i)
            # Analyze the parameter
            if param.startswith("pot-"):
                pot = param[4:]
                if pot in VdWDict:
                    kind     = "vdw"
                    potname  = "VanderWaals" + pot
                    self.vdw = pot
                elif pot.startswith("COULOMB_") and pot[8:] in qdistDict:
                    kind       = "coulomb"
                    self.qdist = pot[8:]
                    potname    = "Coulomb" + self.qdist
                elif pot in SpecialDict:
                    kind    = "special"
                    potname = pot
                else:
                    # Without this the force would be used as it is in the
                    # force field file, or not at all
                    sys.exit("The potential '%s' of the force field file is not supported by the ACT interface to OpenMM" % pot)
            elif param.startswith("nexcl"):
                # Zero is a number of exclusions as well
                if self.nexcl is None:
                    self.nexcl = value
                elif self.nexcl != value:
                    sys.exit("Different exclusions provided for different forces, this is not supported")
            elif param in [ ewaldAlpha, rfShift ]:
                # Set in add_custom_forces
                pass
            else:
                sys.exit("Unknown global parameter '%s'" % param)

        if potname:
            force.setName(potname)
            self.customnbs.append( { "pot": potname, "force": force, "vdw": kind == "vdw", "kind": kind } )

    def init_forces(self):
        """
        Find the nonbonded forces of the system: the NonbondedForce of
        OpenMM and, if the force field file has them, the custom forces
        for the Van der Waals potential and the electrostatics, which
        compute the direct space part instead of the NonbondedForce. Then
        the NonbondedForce does the reciprocal space part of PME, with
        point charges, and of LJPME, with the dispersion coefficients of
        dispersion_coefficients, and corrections are needed for the
        excluded pairs, see add_pme_excl_correction.
        """

        # There always is a regular NonbondedForce
        self.nonbondedforce = None
        for force in self.system.getForces():
            if force.getName().startswith('NonbondedForce'):
                self.nonbondedforce = force
        if not self.nonbondedforce:
            sys.exit("No nonbonded force found")

        if self.verbose:
            tol = self.nonbondedforce.getEwaldErrorTolerance()
            self.txt.write("OpenMM NonBondedForce tolerance %g" % tol)
        # Now for the other forces
        cnbname        = "CustomNonbondedForce"
        dforce         = "DrudeForce"
        DDDforce       = "CustomManyParticleForce"
        self.customnbs = []
        self.my_shell = None
        # The custom nonbonded forces of the force field file get their
        # names first, the force groups come after that
        grouped = []
        for index, force in enumerate(self.system.getForces()):
            fname = force.getName()
            if self.verbose:
                self.txt.write("Found force %s force group %d\n" % (fname, force.getForceGroup() ) )
            if fname in [ cnbname, DDDforce ]:
                # Custom nonbonded forces and three body dispersion
                self.add_customnb(force)
                grouped.append(index)
            elif dforce == fname:
                grouped.append(index)
                self.find_shells_cores(force)
        for index in grouped:
            self.add_force_group(self.system.getForce(index), False)
        # The Van der Waals and Coulomb forces of the force field file
        for cnb in self.customnbs:
            if cnb.get("kind") == "vdw":
                self.custom_vdw = cnb["force"]
            elif cnb.get("kind") == "coulomb":
                self.custom_coulomb = cnb["force"]
        if qdistDict[self.qdist] == qDist.Slater:
            # The screening of Slater charges of the first row and point
            # charges is in the energy expression of the file, see
            # https://github.com/AlexandriaChemistry/ACT/issues/753
            # A file of an older alexandria has no electrostatics at all
            # for Slater charges, which would change the force field.
            coulomb = getattr(self, "custom_coulomb", None)
            if coulomb is None or "screen=" not in coulomb.getEnergyFunction().replace(" ", ""):
                sys.exit("The OpenMM force field file has Slater charges without the expression for their Coulomb interaction. Please make the file again with alexandria gentop -openmm of the same version as ACT-utilities.")
        if not any(cnb["vdw"] for cnb in self.customnbs):
            # OpenMM computes Van der Waals and Coulomb itself
            self.useOpenMMForce = True
        elif self.useOpenMMForce:
            # alexandria gentop writes a custom force unless the native
            # NonbondedForce of OpenMM computes the same: Lennard-Jones
            # with an arithmetic sigma and a geometric epsilon, and point
            # charges.
            sys.exit("useOpenMMForce cannot be used: the native force of OpenMM does not compute the %s potential with %s charges and the combination rules of the force field. Please remove useOpenMMForce from %s." %
                     ( self.vdw, self.qdist, self.datfile ))
        # Check whether the user wants us to use OpenMM forces or ACT forces
        # If we should use OpenMMForce routines
        if not self.useOpenMMForce:
            self.nonbondedforce.setIncludeDirectSpace(False)
        self.add_force_group(self.nonbondedforce, False)

        if self.verbose:
            self.txt.write("***************************\n")
            self.txt.write(f"Number of particles (incl. vsites and drudes):  {self.system.getNumParticles()}\n")
        self.count_forces("Direct space 3")

    def ljpme_expression(self)->str:
        """
        What the reciprocal space part of LJPME computes for a pair of
        particles with dispersion coefficient act_c6, with the opposite
        sign: act_c6*(1-g(r))/r^6, where g(r) = exp(-x^2)*(1+x^2+x^4/2)
        and x = alpha*r. OpenMM uses the Ewald parameter alpha of the
        electrostatics for the dispersion as well. For small x the
        expression is the difference of two numbers close to one, and at
        zero distance, a shell on its core, 0/0; there a series is used.
        """
        alpha  = repr(self.alphaPME)
        series = "%s^6*(1/6-x2/8+x2^2/20-x2^3/72+x2^4/336-x2^5/1920)" % alpha
        return ( "%s*select(step(x2-0.09),(1-exp(-x2)*(1+x2+0.5*x2^2))/r^6,%s);x2=(%s*r)^2" %
                 ( dispersionC6, series, alpha ) )

    def ljpme_grid_fraction(self, r:float)->float:
        """ The part 1-g(r) of the dispersion of a pair at distance r that the reciprocal space part of LJPME computes """
        x2 = (self.alphaPME*r)**2
        return 1-math.exp(-x2)*(1+x2+0.5*x2*x2)

    def pair_potential(self, force, platformName:str="Reference"):
        """
        Returns a function of the parameters of two particles, pa and pb,
        and their distance r that gives their energy with the potential of
        the custom nonbonded force, without cut-off, on the OpenMM
        platform platformName: Reference computes in double precision, the
        others mostly in single precision.
        """
        pair = openmm.CustomNonbondedForce(force.getEnergyFunction())
        for i in range(force.getNumGlobalParameters()):
            pair.addGlobalParameter(force.getGlobalParameterName(i), force.getGlobalParameterDefaultValue(i))
        for i in range(force.getNumPerParticleParameters()):
            pair.addPerParticleParameter(force.getPerParticleParameterName(i))
        pair.setNonbondedMethod(openmm.CustomNonbondedForce.NoCutoff)
        system = openmm.System()
        for i in range(2):
            system.addParticle(1.0)
            pair.addParticle(force.getParticleParameters(0))
        system.addForce(pair)
        context = openmm.Context(system, openmm.VerletIntegrator(0.001),
                                 openmm.Platform.getPlatformByName(platformName))
        current = []

        def energy(pa, pb, r:float)->float:
            if current != [ pa, pb ]:
                pair.setParticleParameters(0, pa)
                pair.setParticleParameters(1, pb)
                pair.updateParametersInContext(context)
                current[:] = [ pa, pb ]
            context.setPositions([ Vec3(0, 0, 0), Vec3(r, 0, 0) ])
            return context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(kilojoule_per_mole)
        return energy

    @staticmethod
    def particle_kinds(force):
        """
        Returns the kinds of particles of a nonbonded force, the different
        sets of parameters, and the kind of each particle
        """
        kinds = []
        kind  = []
        for index in range(force.getNumParticles()):
            params = tuple(force.getParticleParameters(index))
            if not params in kinds:
                kinds.append(params)
            kind.append(kinds.index(params))
        return kinds, kind

    def tail_integrals(self, potential, npoint:int):
        """
        The integrals beyond the cut-off rc of a potential V(r), with
        u = rc/r and Gauss-Legendre quadrature with npoint points: that of
        -V*r^6*u^2 from zero to one, which is -rc^3 int_rc^infinity r^2 V dr,
        a smooth function if the potential decays as 1/r^6, and that of
        u^2*(1-g(r)) for LJPME, see ljpme_grid_fraction, if there is an
        Ewald parameter.
        """
        cutoff = self.nonbondedCutoff
        nodes, weights = np.polynomial.legendre.leggauss(npoint)
        total = 0.0
        norm  = 0.0
        for node, weight in zip(nodes, weights):
            u = 0.5*(node+1)
            r = cutoff/u
            total -= 0.5*weight*u*u*potential(r)*r**6
            if hasattr(self, "alphaPME"):
                norm += 0.5*weight*u*u*self.ljpme_grid_fraction(r)
        return total, norm

    def integrable(self, potential):
        """
        Returns whether a potential can be integrated beyond the cut-off,
        that is whether it decays faster than 1/r^3, with the integrals of
        tail_integrals. The quadrature with 32 and 48 points gives the same
        to 1e-4 if it does.
        """
        total, _ = self.tail_integrals(potential, 32)
        check, _ = self.tail_integrals(potential, 48)
        return math.isfinite(total) and math.isfinite(check) and abs(total-check) <= 1e-4*abs(check)+1e-12

    def check_long_range_correction(self, force):
        """
        For the long range correction of a custom nonbonded force OpenMM
        integrates the potential of each pair of kinds of particles beyond
        the cut-off, see CustomNonbondedForceImpl.cpp of OpenMM. It does so
        in single precision, at distances up to about 10^5 times the
        cut-off, and if the integral does not converge it stops the
        program from a thread, which python cannot catch. Therefore the
        potential is checked first: it has to be finite at those distances
        in single precision, which the CPU platform of OpenMM computes in,
        and it has to decay faster than 1/r^3, see
        https://github.com/AlexandriaChemistry/ACT/issues/1733
        """
        cutoff   = self.nonbondedCutoff
        kinds, _ = self.particle_kinds(force)
        double   = self.pair_potential(force, "Reference")
        try:
            single = self.pair_potential(force, "CPU")
        except Exception:
            single = None
            self.txt.write("WARNING: no CPU platform in OpenMM, the Van der Waals potential is not checked in single precision for the long range correction.\n")
        # The distances where OpenMM evaluates the potential, cutoff/x with
        # x = (i+0.5)/3^k for k up to 10
        far = [ cutoff*2*3**k for k in range(11) ]
        for a in range(len(kinds)):
            for b in range(a, len(kinds)):
                pair = ( self.vdw, self.vdw_parameter_string(force, kinds[a]), self.vdw_parameter_string(force, kinds[b]) )
                if single:
                    for r in far:
                        if not math.isfinite(single(kinds[a], kinds[b], r)):
                            sys.exit("The long range correction (useDispersionCorrection) cannot be used: the Van der Waals potential %s of particles with parameters %s and %s is not a number in single precision at %g nm, where OpenMM evaluates it for the correction. Please set useDispersionCorrection = False." %
                                     ( pair + ( r, ) ))
                if not self.integrable(lambda r: double(kinds[a], kinds[b], r)):
                    sys.exit("The long range correction (useDispersionCorrection) cannot be used: the Van der Waals potential %s of particles with parameters %s and %s decays too slowly to integrate it beyond the cut-off. Please set useDispersionCorrection = False." %
                             pair)

    def ljpme_pair_potentials(self, force):
        """
        What LJPME needs to know of the Van der Waals potential V_ab of
        each pair of kinds of particles a and b, where a kind is a set of
        parameters. The reciprocal space part of OpenMM gives a pair of
        particles beyond the cut-off rc the energy -C (1-g(r))/r^6,
        whatever the potential of the force field is, see ljpme_expression.
        The coefficient that a pair should have is such that this has the
        same integral over the volume beyond the cut-off as the potential,

        C_ab = -int_rc^infinity r^2 V_ab(r) dr / int_rc^infinity r^2 (1-g(r))/r^6 dr

        see the section on long range dispersion in the reference manual of
        ACT. For Lennard-Jones this is close to 4*epsilon*sigma^6, but it
        includes other terms of the potential beyond the cut-off, such as
        the repulsion and the higher dispersion terms. The potential is
        that of the force field file, with its combination rules,
        evaluated by OpenMM for two particles. With u = rc/r the first
        integral is that of -V*r^6*u^2 from zero to one, a smooth function
        if the potential decays as 1/r^6, and the second that of
        u^2*(1-g), which is close to 1/3.

        Sets
        - ljpme_kinds: the parameters of each kind,
        - ljpme_kind: the kind of each particle,
        - ljpme_target: the matrix of the coefficients C_ab,
        - ljpme_at_cutoff: the matrix of the potentials V_ab(rc),
        - ljpme_norm: the second integral times rc^3.
        """
        cutoff  = self.nonbondedCutoff
        energy  = self.pair_potential(force, "Reference")
        self.ljpme_kinds, self.ljpme_kind = self.particle_kinds(force)
        nkind                = len(self.ljpme_kinds)
        self.ljpme_target    = np.zeros(( nkind, nkind ))
        self.ljpme_at_cutoff = np.zeros(( nkind, nkind ))
        self.ljpme_norm      = 1.0/3.0
        for a in range(nkind):
            for b in range(a, nkind):
                def potential(r:float)->float:
                    return energy(self.ljpme_kinds[a], self.ljpme_kinds[b], r)
                if not self.integrable(potential):
                    sys.exit("LJPME cannot be used with this force field: the Van der Waals potential %s of particles with parameters %s and %s decays too slowly to integrate it beyond the cut-off." %
                             ( self.vdw, self.vdw_parameter_string(force, self.ljpme_kinds[a]),
                               self.vdw_parameter_string(force, self.ljpme_kinds[b]) ))
                check, checkNorm           = self.tail_integrals(potential, 48)
                self.ljpme_norm            = checkNorm
                self.ljpme_target[a][b]    = self.ljpme_target[b][a]    = check/checkNorm
                self.ljpme_at_cutoff[a][b] = self.ljpme_at_cutoff[b][a] = potential(cutoff)

    def ljpme_pair_weights(self):
        """
        Returns the matrix of the number of pairs of particles of each
        pair of kinds, in which a particle makes half a pair with itself,
        for its periodic images.
        """
        nkind  = len(self.ljpme_kinds)
        counts = np.array([ self.ljpme_kind.count(a) for a in range(nkind) ], dtype=float)
        weight = np.outer(counts, counts)
        for a in range(nkind):
            weight[a][a] *= 0.5
        return weight

    def fit_dispersion(self, target, weight)->list:
        """
        The dispersion coefficient of each kind of particle for LJPME.
        The reciprocal space part of OpenMM uses the geometric mean of
        the coefficients of two particles for a pair, sqrt(c_a*c_b), which
        cannot be equal to the coefficient C_ab that each pair of kinds
        should have, see ljpme_pair_potentials, unless the combination
        rules of the force field happen to give that. The sum over all
        pairs of particles of the squared difference, the sum over the
        pairs of kinds of weight_ab*(sqrt(c_a*c_b)-C_ab)^2, is minimized
        here, as in the section on long range dispersion of the reference
        manual of ACT, starting from the coefficients of pairs of the same
        kind, c_a = C_aa.
        The arguments are the matrix C_ab and the matrix of the number of
        pairs. Returns the coefficients c_a, none of which is negative.
        """
        nkind = len(target)
        scale = np.max(np.abs(target)) if nkind > 0 else 0.0
        if scale == 0:
            return [ 0.0 ]*nkind
        goal   = target/scale
        # Kinds without any Van der Waals interaction have no coefficient
        active = [ a for a in range(nkind) if np.any(goal[a] != 0) ]
        pairs  = [ ( i, j ) for i in range(len(active)) for j in range(i, len(active)) ]
        root   = [ math.sqrt(weight[active[i]][active[j]]) for i, j in pairs ]

        def residuals(x):
            return np.array([ root[k]*(x[i]*x[j] - goal[active[i]][active[j]]) for k, ( i, j ) in enumerate(pairs) ])

        x       = np.array([ math.sqrt(max(goal[a][a], 0.0)) for a in active ])
        res     = residuals(x)
        cost    = float(res @ res)
        damping = 1e-3
        # Levenberg-Marquardt
        for iteration in range(500):
            jacobian = np.zeros(( len(pairs), len(active) ))
            for k, ( i, j ) in enumerate(pairs):
                jacobian[k][i] += root[k]*x[j]
                jacobian[k][j] += root[k]*x[i]
            hessian  = jacobian.T @ jacobian
            gradient = jacobian.T @ res
            diagonal = np.diag(hessian).copy()
            diagonal[diagonal == 0] = 1.0
            step     = np.linalg.lstsq(hessian + damping*np.diag(diagonal), -gradient, rcond=None)[0]
            trial    = np.maximum(x + step, 0.0)
            trialRes = residuals(trial)
            trialCost = float(trialRes @ trialRes)
            if trialCost < cost:
                done    = cost - trialCost <= 1e-14*cost
                x, res, cost = trial, trialRes, trialCost
                damping = max(damping/3, 1e-12)
                if done:
                    break
            else:
                damping *= 5
                if damping > 1e12:
                    break
        coefficients = [ 0.0 ]*nkind
        for i, a in enumerate(active):
            coefficients[a] = float(x[i]*x[i]*scale)
        return coefficients

    def dispersion_coefficients(self, force)->list:
        """
        The dispersion coefficient c of each particle for LJPME, with
        which the reciprocal space part of OpenMM gives a pair of
        particles i and j beyond the cut-off the energy
        -sqrt(c_i*c_j)*(1-g(r))/r^6. They are fitted to the coefficients
        that the pairs of kinds of particles should have, see
        ljpme_pair_potentials, which has to be called first, and
        fit_dispersion.
        """
        kinds = self.fit_dispersion(self.ljpme_target, self.ljpme_pair_weights())
        return [ kinds[kind] for kind in self.ljpme_kind ]

    def ljpme_report(self, force, kindCoefficients:list, weight):
        """ Write the dispersion coefficients and what the fit leaves to the output file """
        nkind = len(self.ljpme_kinds)
        for a in range(nkind):
            self.txt.write("LJPME dispersion coefficient %g kJ/mol nm^6 (of two such particles: %g) for %s\n" %
                           ( kindCoefficients[a], self.ljpme_target[a][a],
                             self.vdw_parameter_string(force, self.ljpme_kinds[a]) ))
            if self.ljpme_target[a][a] < 0:
                self.txt.write("WARNING: the Van der Waals potential %s with parameters %s is repulsive beyond the cut-off of %g nm.\n" %
                               ( self.vdw, self.vdw_parameter_string(force, self.ljpme_kinds[a]), self.nonbondedCutoff ))
        self.txt.write("LJPME pairs of kinds of particles: the coefficient of the potential beyond the cut-off, that of the reciprocal space part, their difference and the shift at the cut-off\n")
        for a in range(nkind):
            for b in range(a, nkind):
                if weight[a][b] > 0 and ( self.ljpme_target[a][b] != 0 or kindCoefficients[a]*kindCoefficients[b] > 0 ):
                    recip = math.sqrt(kindCoefficients[a]*kindCoefficients[b])
                    self.txt.write("LJPME kinds %d %d: %g %g kJ/mol nm^6, %+.2f%%, shift %g kJ/mol\n" %
                                   ( a, b, self.ljpme_target[a][b], recip,
                                     100*( recip-self.ljpme_target[a][b] )/abs(self.ljpme_target[a][b])
                                     if self.ljpme_target[a][b] != 0 else float("inf"),
                                     self.ljpme_shift[a][b] ))

    def vdw_parameter_string(self, force, params)->str:
        """ The names and values of the parameters of a particle """
        return " ".join("%s=%g" % ( force.getPerParticleParameterName(i), params[i] ) for i in range(len(params)))

    def setup_vdw_force(self):
        """
        The Van der Waals force of the force field file has its whole
        energy expression, with the combination rules of the force field.
        Only with LJPME it gets a term, for the dispersion that OpenMM
        computes in reciprocal space.
        """
        force = self.custom_vdw
        self.vdw_pme_excl_corr_expression = None
        self.vdw_expression = force.getEnergyFunction()
        if self.nonbondedMethod == LJPME:
            # The potential of each pair of kinds of particles beyond and
            # at the cut-off, and the dispersion coefficient of each
            # particle, before the force changes
            self.ljpme_pair_potentials(force)
            self.dispersion = self.dispersion_coefficients(force)
            nkind           = len(self.ljpme_kinds)
            kindC6          = [ self.dispersion[self.ljpme_kind.index(a)] for a in range(nkind) ]
            weight          = self.ljpme_pair_weights()
            cutoff          = self.nonbondedCutoff
            # The reciprocal space part computes -c6*(1-g(r))/r^6 for all
            # pairs of particles, see ReferenceLJCoulombIxn.cpp of OpenMM.
            # Within the cut-off the potential of the force field is used
            # instead, so the force adds c6*(1-g(r))/r^6 to it, and the
            # same is needed for the excluded pairs, see
            # add_pme_excl_correction. This is what GROMACS does for
            # combination rules that are not geometric, here for any
            # potential, see the section on Lennard-Jones PME of its
            # reference manual and
            # https://github.com/AlexandriaChemistry/ACT/issues/1717
            ljpme, _, x2 = self.ljpme_expression().partition(";")
            self.vdw_pme_excl_corr_expression = self.ljpme_expression()
            if self.debug:
                self.txt.write("DBG: vdw_pme_excl_corr_expression '%s'\n" % self.vdw_pme_excl_corr_expression)
            # At the cut-off the potential of a pair goes from that of the
            # force field to what the reciprocal space part gives. The
            # difference is taken out with a constant for each pair of
            # kinds, such that the energy is continuous, as OpenMM does for
            # its own force and GROMACS with its potential shift. A
            # switching function makes the force take the difference to
            # zero itself.
            self.ljpme_shift = np.zeros(( nkind, nkind ))
            shifted          = not self.sim_params.getBool('useSwitchingFunction', False)
            if shifted:
                grid = self.ljpme_grid_fraction(cutoff)/cutoff**6
                for a in range(nkind):
                    for b in range(nkind):
                        self.ljpme_shift[a][b] = -( self.ljpme_at_cutoff[a][b] +
                                                    math.sqrt(kindC6[a]*kindC6[b])*grid )
            # The potential, and the definitions that it needs
            potential, _, definitions = force.getEnergyFunction().partition(";")
            if shifted:
                ljpme += "+%s(%s1,%s2)" % ( dispersionShift, dispersionKind, dispersionKind )
                force.addTabulatedFunction(dispersionShift,
                                           openmm.Discrete2DFunction(nkind, nkind,
                                                                     [ float(self.ljpme_shift[a][b])
                                                                       for b in range(nkind) for a in range(nkind) ]))
            # The dispersion coefficient of a pair for LJPME is the
            # geometric mean of those of the particles, which is how OpenMM
            # computes the reciprocal space part. This has nothing to do
            # with the combination rules of the force field.
            self.vdw_expression = ( potential + "+" + ljpme + ";" + x2 + ";" +
                                    definitions.strip().rstrip(";") +
                                    "; %s = sqrt(%s1*%s2);" % ( dispersionC6, dispersionC6, dispersionC6 ) )
            force.setEnergyFunction(self.vdw_expression)
            force.addPerParticleParameter(dispersionC6)
            if shifted:
                force.addPerParticleParameter(dispersionKind)
            for index in range(force.getNumParticles()):
                ppp = list(force.getParticleParameters(index))
                ppp.append(self.dispersion[index])
                if shifted:
                    ppp.append(self.ljpme_kind[index])
                force.setParticleParameters(index, ppp)
                # The reciprocal space part of OpenMM takes the coefficient
                # from the Lennard-Jones parameters, 4*epsilon*sigma^6.
                # The direct space part of this force is not used.
                [ charge, _, _ ] = self.nonbondedforce.getParticleParameters(index)
                self.nonbondedforce.setParticleParameters(index, charge, 1.0, 0.25*self.dispersion[index])
            # What the reciprocal space part cannot give, since the
            # coefficient of a pair is a geometric mean there: for a
            # uniform density beyond the cut-off the energy of all pairs
            # of particles is this constant divided by the volume of the
            # box, see add_pme_excl_correction.
            self.ljpme_residual = 0.0
            for a in range(nkind):
                for b in range(a, nkind):
                    self.ljpme_residual += ( 4*math.pi*self.ljpme_norm/cutoff**3*weight[a][b]*
                                             ( math.sqrt(kindC6[a]*kindC6[b])-self.ljpme_target[a][b] ) )
            self.ljpme_report(force, kindC6, weight)
            self.txt.write("LJPME: %g kJ/mol nm^3 divided by the volume of the box corrects for the pairs beyond the cut-off of which the reciprocal space part has another coefficient.\n" %
                           self.ljpme_residual)
            if self.vdw == "LJ12_6_4":
                msg = "WARNING: with LJPME the 1/r^4 term of the LJ12_6_4 potential is summed as 1/r^6 beyond the cut-off, with the same integral.\n"
                self.txt.write(msg)
                sys.stderr.write(msg)
        self.txt.write("vdw_expression = '%s'\n" % self.vdw_expression)

    def set_nb_method(self, force):
        if self.nonbondedMethod == NoCutoff:
            force.setNonbondedMethod(openmm.CustomNonbondedForce.NoCutoff)
        elif not self.useOpenMMForce:
            force.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffPeriodic)

    def useLongRangeCorrection(self)->bool:
        """
        Whether the custom van der Waals force gets the long range correction
        of OpenMM, which integrates the potential beyond the cut-off assuming
        a uniform density. This requires useDispersionCorrection, a periodic
        system with a cut-off and a potential that decays as a power of the
        distance. With LJPME the dispersion beyond the cut-off is computed
        in reciprocal space already.
        """
        return (self.sim_params.getBool('useDispersionCorrection', False) and
                self.nonbondedMethod in [ CutoffPeriodic, Ewald, PME ] and
                VdWDict[self.vdw].get("dispersionTail", False))

    def do_force_settings(self, force, longRangeCorrection:bool=False):
        """
        Settings of a nonbonded force.
        The native NonbondedForce gets the dispersion correction if
        useDispersionCorrection is set, a CustomNonbondedForce the long
        range correction if longRangeCorrection is True. That should be the
        case only for the van der Waals force, see useLongRangeCorrection,
        not for instance for electrostatics.
        """
        force.setCutoffDistance(self.nonbondedforce.getCutoffDistance())
        useSwitching = self.sim_params.getBool('useSwitchingFunction', False)
        force.setUseSwitchingFunction(useSwitching)
        if useSwitching:
            force.setSwitchingDistance(self.sim_params.getFloat('SwitchDistance', 0))

        if isinstance(force, openmm.NonbondedForce):
            force.setUseDispersionCorrection(self.sim_params.getBool('useDispersionCorrection', False))
        elif isinstance(force, openmm.CustomNonbondedForce):
            force.setUseLongRangeCorrection(longRangeCorrection)
        if hasattr(force, 'setReactionFieldDielectric'):
            if 'dielectricConstant' in self.sim_params.params:
                force.setReactionFieldDielectric(self.sim_params.getFloat('dielectricConstant'))
        if self.verbose:
            if hasattr(force, "getNumExclusions"):
                mynexcl = force.getNumExclusions()
            else:
                mynexcl = force.getNumExceptions()
            self.txt.write("There are %d particles in %s and %d exclusions\n" %
                           ( force.getNumParticles(), force.getName(), mynexcl ))

    def add_custom_forces(self):
        """
        Set up the nonbonded forces. OpenMM computes Lennard-Jones and point
        charges itself. All else is in custom forces of the force field
        file, one for Van der Waals and one for electrostatics, with their
        energy expressions; here they get the settings of the simulation.
        """
        self.charges = []
        for index in range(self.nonbondedforce.getNumParticles()):
            charge, _, _ = self.nonbondedforce.getParticleParameters(index)
            self.charges.append(self.get_value(charge))
        if self.useOpenMMForce:
            self.txt.write("Using native OpenMM forces\n")
            self.set_nb_method(self.nonbondedforce)
            self.do_force_settings(self.nonbondedforce)
            return
        if not hasattr(self, "custom_coulomb"):
            sys.exit("The force field file has a custom force for Van der Waals but none for electrostatics")
        # OpenMM uses Reaction Field if a Cutoff is specified. Even with
        # a dielectric constant of 1, there is a constant off-set in the
        # energy we have to take into account. If the dielectric constant
        # is NOT 1, this will not work.
        # http://docs.openmm.org/7.1.0/userguide/theory.html#coulomb-interaction-with-cutoff
        if ('dielectricConstant' in self.sim_params.params and
            1 != self.sim_params.getFloat('dielectricConstant')):
            sys.exit("No support for dielectric constant other than 1.0 with custom forces")
        # It seems this is not needed for PME, but it prevent confusing
        # numbers in the log file.
        if hasattr(self.nonbondedforce, 'setReactionFieldDielectric'):
            if 'dielectricConstant' in self.sim_params.params:
                self.nonbondedforce.setReactionFieldDielectric(self.sim_params.getFloat('dielectricConstant'))

        # The Coulomb expression of the force field file has two global
        # parameters for the long range part, which are zero without
        # cut-off. With particle mesh Ewald the native NonbondedForce
        # computes the reciprocal space part with point charges, and the
        # custom force the rest: the screened Coulomb interaction minus
        # that of the point charges in reciprocal space, erf(alpha*r)/r,
        # see https://github.com/openmm/openmm/issues/3676
        # With a plain cut-off the potential is shifted to zero there.
        globalValues = { ewaldAlpha: 0.0, rfShift: 0.0 }
        if self.nonbondedMethod in [ PME, LJPME ]:
            globalValues[ewaldAlpha] = self.alphaPME
        elif self.nonbondedMethod in [ CutoffNonPeriodic, CutoffPeriodic ]:
            globalValues[rfShift] = 1.0/self.nonbondedCutoff
        elif self.nonbondedMethod != NoCutoff:
            sys.exit("The nonbonded method %s is not supported with custom forces" % self.sim_params.getStr('nonbondedMethod'))
        coulomb = self.custom_coulomb
        found   = []
        for i in range(coulomb.getNumGlobalParameters()):
            name = coulomb.getGlobalParameterName(i)
            if name in globalValues:
                coulomb.setGlobalParameterDefaultValue(i, globalValues[name])
                found.append(name)
        if sorted(found) != sorted(globalValues.keys()):
            sys.exit("The electrostatics of the force field file has no global parameters %s and %s" % ( ewaldAlpha, rfShift ))
        if self.verbose:
            self.txt.write("Electrostatics function %s '%s' with %s\n" %
                           ( coulomb.getName(), coulomb.getEnergyFunction(), str(globalValues) ))

        # Van der Waals
        self.setup_vdw_force()
        # General settings for the nonbonded forces. Only the Van der
        # Waals force can get a long range correction.
        self.do_force_settings(self.nonbondedforce)
        if self.useLongRangeCorrection():
            self.check_long_range_correction(self.custom_vdw)
        for force, longRange in [ ( self.custom_vdw, self.useLongRangeCorrection() ),
                                  ( self.custom_coulomb, False ) ]:
            self.set_nb_method(force)
            self.do_force_settings(force, longRange)

    #################################################

    def check_dist(self, iatom:int, jatom:int):
        dist2 = 0
        if hasattr(self, 'core_shell') and (( iatom, jatom ) in self.core_shell or ( jatom, iatom ) in self.core_shell):
            return dist2
        for m in range(3):
            dist2 += (self.get_value(self.positions[iatom][m]) - self.get_value(self.positions[jatom][m]))**2
        dist = math.sqrt(dist2)
        if abs(dist) < 0.001: # nm
            self.txt.write("Particles %d and %d have distance %g. Please check your force field, e.g. the virtual site definitions.\n" % ( iatom, jatom, dist ) )
        return dist

    def get_nb_excl(self):
        # Extract exclusions/exceptions from NonbondedForce for use in correcting PME
        # exclusions.
        self.nb_excl = {}
        self.txt.write("NonbondedForce has %d exclusions.\n" % self.nonbondedforce.getNumExceptions())
        for index in range(self.nonbondedforce.getNumExceptions()):
            # Just get the excluded atoms from the regular NB force
            iatom, jatom, *_ = self.nonbondedforce.getExceptionParameters(index)
            cexcl = ( iatom, jatom )

            allParam = None
            customVdw = any(cnb["vdw"] for cnb in self.customnbs)
            if not customVdw:
                # Get the parameters from the standard NB force
                *iparameters, = self.nonbondedforce.getParticleParameters(iatom)
                *jparameters, = self.nonbondedforce.getParticleParameters(jatom)
                allParam      = {parameter: [self.get_value(iparameters[idx]), self.get_value(jparameters[idx])] for parameter, idx in self.parameter_indices["NonbondedForce"].items()} # NonbondedForce also stores unit
                if self.debug:
                    self.txt.write(f" default nonbonded force i {', '.join([f'{parameter}={self.get_value(iparameters[idx])}' for parameter, idx in self.parameter_indices['NonbondedForce'].items()])}\n")
                    self.txt.write(f" default nonbonded force j {', '.join([f'{parameter}={self.get_value(jparameters[idx])}' for parameter, idx in self.parameter_indices['NonbondedForce'].items()])}\n")
            else:
                # or get the parameters from the Custom NB force
                for cnb in self.customnbs:
                    if cnb["vdw"]:
                        vdwforce = cnb["force"]
                        *iparameters, = vdwforce.getParticleParameters(iatom)
                        *jparameters, = vdwforce.getParticleParameters(jatom)
                        fname = vdwforce.getName()
                        allParam      = {parameter: [iparameters[idx], jparameters[idx]] for parameter, idx in self.parameter_indices[fname].items()}
                        # The charges are not in the Van der Waals force
                        allParam["charge"] = [ self.charges[iatom], self.charges[jatom] ]
                        if self.debug:
                            self.txt.write(f" custom nonbonded force i {', '.join([f'{parameter}={iparameters[idx]}' for parameter, idx in self.parameter_indices[fname].items()])}\n")
                            self.txt.write(f" custom nonbonded force j {', '.join([f'{parameter}={jparameters[idx]}' for parameter, idx in self.parameter_indices[fname].items()])}\n")

            self.nb_excl[cexcl] = allParam

    def add_customnb_excls(self, myforce):
        if self.nexcl is None:
            sys.exit("Please make sure nexcl is set in your force field file")
        self.txt.write("Will generate %d exclusions for %s\n" % ( self.nexcl, myforce.getName() ) )
        # First generate exclusions based on real bonds
        myforce.createExclusionsFromBonds(self.bonds, self.nexcl)
        # Make LookUp table for exclusion
        exdict = {}
        for index in range(myforce.getNumExclusions()):
            i, j = myforce.getExclusionParticles(index)
            if not i in exdict:
                exdict[i] = set()
            if not j in exdict:
                exdict[j] = set()
            exdict[i].add(j)
            exdict[j].add(i)
        self.txt.write("Created exclusion dictionary with %d keys\n" % ( len(exdict) ) )
        origdict = copy.deepcopy(exdict)
        if self.debug:
            self.txt.write("origdict %s\n" % ( str(origdict) ) )
            self.txt.write("exdict before adding vsite stuff %s\n" % ( str(exdict) ) )
        # Now add exclusion from vsites to constructing atoms, but avoid adding doubles
        # or OpenMM will puke.
        nvsiteexcl = 0
        for loop in range(2):
            for index in range(myforce.getNumParticles()):
                if self.system.isVirtualSite(index):
                    vsite = self.system.getVirtualSite(index)
                    self.txt.write("Found vsite %d based on %d cores\n" % ( index, vsite.getNumParticles() ) )
                    for j in range(vsite.getNumParticles()):
                        core = vsite.getParticle(j)
                        if not core in exdict:
                            if self.debug:
                                self.txt.write("DBG: did not find core %d in exdict\n" % core)
                            exdict[core] = set()
                        exdict[core].add(index)
                        for k in exdict[core]:
                            if not k in exdict:
                                if self.debug:
                                    self.txt.write("DBG: did not find exclusion %d from core %d in exdict\n" %
                                                   ( k, core ) )
                                exdict[k] = set()
                            exdict[k].add(index)
                            if not index in exdict:
                                if self.debug:
                                    self.txt.write("DBG: did not find index %d in exdict\n" %
                                                   ( index ) )
                                exdict[index] = set()
                            exdict[index].add(k)
                            nvsiteexcl += 1
        self.txt.write("Exclusion dictionary now has %d keys, added %d vsite-excls\n" % ( len(exdict), nvsiteexcl ) )
        if self.debug:
            self.txt.write("exdict after adding vsite stuff %s\n" % ( str(exdict) ) )

        if hasattr(self, "core_shell"):
            self.txt.write("There are %d core-shell pairs\n" % len(self.core_shell) )
            # First add the core-shell pairs. Need to run twice to get mutual shells in exclusion list.
            for loop in range(2):
                for core, shell in self.core_shell:
                    if not core in exdict:
                        if self.debug:
                            self.txt.write("DBG: did not find core %d in exdict\n" %
                                           ( core ) )
                        exdict[core] = set()
                    exdict[core].add(shell)
                    exdict[shell] = set()
                    exdict[shell].add(core)
            if self.debug:
                self.txt.write("exdict step 3 %s\n" % str(exdict))
            # Then loop over the exclusions of the core
            for loop in range(2):
                for core, shell in self.core_shell:
                    for k in exdict[core]:
                        if not shell == k:
                            exdict[k].add(shell)
                            exdict[shell].add(k)
        # Mirror exclusion dict
        for i in exdict:
            for j in exdict[i]:
                if not j in exdict:
                    exdict[j] = set()
                exdict[j].add(i)
        if self.debug:
            self.txt.write("Final exclusion dict: %s\n" % str(exdict))
        for i in exdict.keys():
            for j in exdict[i]:
                if i == j:
                    continue
                if i < j and ((not i in origdict or not (i in origdict and j in origdict[i])) and
                              (not j in origdict or not (j in origdict and i in origdict[j]))):
                    myforce.addExclusion( i, j )

        self.txt.write("Found CustomNonbonded function %s with %d exclusions\n" %
                       (myforce.getName(), myforce.getNumExclusions() ) )
        if self.debug:
            # First make a list
            final_excl = []
            for index in range(myforce.getNumExclusions()):
                # Just get the excluded atoms from the custom NB force
                iatom, jatom = myforce.getExclusionParticles(index)
                final_excl.append( ( iatom, jatom ) )
            # Print it sorted
            for fe in sorted(final_excl):
                self.txt.write("Exclusion %d %d\n" % ( fe[0], fe[1] ))

    def add_pme_excl_correction(self):
        if self.useOpenMMForce:
            return
        if not self.nonbondedMethod in [ PME, LJPME ]:
            return
        # First fetch the exclusions
        if not hasattr(self, "nb_excl"):
            self.get_nb_excl()

        # Information on how to use PME with custom Coulomb
        # https://github.com/openmm/openmm/issues/3676
        # PME uses full charges, so subtract those and add
        # TODO fetch this number from system.context
        # The reciprocal space part of LJPME includes the excluded pairs,
        # which is taken out here
        vdw_pme_excl_corr = None
        if self.nonbondedMethod == LJPME and self.vdw_pme_excl_corr_expression:
            vdw_pme_excl_corr = openmm.CustomBondForce(self.vdw_pme_excl_corr_expression)
            # As the correction for the electrostatics below
            vdw_pme_excl_corr.setUsesPeriodicBoundaryConditions(True)
            vdw_pme_excl_corr.setName("VanderWaalsPMEExclusionCorrection")
            vdw_pme_excl_corr.addPerBondParameter(dispersionC6)

        qq_pme_excl_corr      = None
        qq_pme_excl_corr_self = None
        if self.nonbondedMethod in [ PME, LJPME ]:
            # Essmann1995, eqn. 2.5
            # The factor 1/2 is taken into acount by including the exclusions
            # in one direction only.
            # Limit[Erf[alpha2 r]/r, r -> 0] = (2 alpha)/Sqrt[\[Pi]]
            erf0 = 2*self.alphaPME/math.sqrt(math.pi)
            # Using the select statement hopefully prevents overflows
            qq_pme_excl_corr_expression = ( "-(%s*qiqj*select(r,erf(%s*r)/r,%f))" % ( ONE_4PI_EPS0, self.alphaPME, erf0 ) )
            if self.verbose:
                self.txt.write("qq_recip_corr '%s'\n" % qq_pme_excl_corr_expression)
            qq_pme_excl_corr  = openmm.CustomBondForce(qq_pme_excl_corr_expression)
            # New at 250221. Was this the culprit? Maybe not.
            qq_pme_excl_corr.setUsesPeriodicBoundaryConditions(True)
            qq_pme_excl_corr.setName("CoulombPMEExclusionCorrection")
            qq_pme_excl_corr.addPerBondParameter("qiqj")
            # OpenMM uses point charges for PME. No need to correct for this though since 
            # this is taken care of in the reciprocal part.
            # TODO: check whether there is a difference between PC and Gaussian charges.
            # Eqn. 2.5 in Essmann1995a
            if False:
                qq_pme_excl_corr_self_expression = ("-%g*charge^2;" % ( 2*self.alphaPME*ONE_4PI_EPS0/math.sqrt(math.pi) ) )
                qq_pme_excl_corr_self = openmm.CustomCompoundBondForce(1, qq_pme_excl_corr_self_expression)
                qq_pme_excl_corr_self.addPerBondParameter("charge")
                qq_pme_excl_corr_self.setName("CoulombPMESelfEnergy")

        # Now loop over missing exclusions
        for ( iatom, jatom ) in self.nb_excl:
            allParam = self.nb_excl[(iatom, jatom)]
            # Van der Waals part
            # Always add the PME exclusion, independent of our own exclusion settings.
            # This is necessary since we turned off direct-space evaluation in OpenMM
            # and therefore the PME-exclusions are not computed either.
            # The dispersion coefficient of the pair is that of the
            # reciprocal space part, the geometric mean, see setup_vdw_force
            if vdw_pme_excl_corr:
                c6 = math.sqrt(self.dispersion[iatom]*self.dispersion[jatom])
                if c6 > 0:
                    vdw_pme_excl_corr.addBond(iatom, jatom, [ c6 ])
                    if self.debug:
                        self.txt.write("Adding vdw_pme_excl_corr iatom %d jatom %d c6 %g\n" % ( iatom, jatom, c6 ))
            # Coulomb part
            # When using PME, add the PME exclusion, independent of our own exclusion settings
            if qq_pme_excl_corr:
                qiqj = allParam['charge'][0]*allParam['charge'][1]
                dist = self.check_dist(iatom, jatom)
                qq_pme_excl_corr.addBond(iatom, jatom, [qiqj])
                if self.debug:
                    self.txt.write(f"Adding Coul PME corr i {iatom} j {jatom} qi*qj {qiqj} dist %g\n" % dist)

        # Finally single particle self interaction
        # TODO: This is not needed. Throw away?
        # Does this differ between PC and Gaussian charges?
        if qq_pme_excl_corr_self:
            for index in range(self.nonbondedforce.getNumParticles()):
                [ charge, _, _ ] = self.nonbondedforce.getParticleParameters(index)
                # Since the addBond routine cannot know how many atoms are
                # part of this, atoms have to be specified as a list.
                qq_pme_excl_corr_self.addBond([ index ], [ charge ])

        # Finish off. Did we add any exclusion or PME corrections?
        for myforce in [ vdw_pme_excl_corr, qq_pme_excl_corr, qq_pme_excl_corr_self ]:
            if myforce and 0 < myforce.getNumBonds():
                self.add_force_group(myforce, True)
                self.system.addForce(myforce)
                mystring = ( "%s %d entries" % ( myforce.getName(), myforce.getNumBonds()))
                self.count_forces(mystring)
        # With LJPME, the pairs beyond the cut-off of which the reciprocal
        # space part has another dispersion coefficient than the potential
        # has, as a function of the volume, see setup_vdw_force. A barostat
        # takes it into account that way.
        if self.nonbondedMethod == LJPME and getattr(self, "ljpme_residual", 0.0) != 0.0:
            if hasattr(openmm, "CustomVolumeForce"):
                residual = openmm.CustomVolumeForce("%s/v" % dispersionResidual)
                residual.addGlobalParameter(dispersionResidual, self.ljpme_residual)
                residual.setName("VanderWaalsPMEResidualCorrection")
                self.add_force_group(residual, True)
                self.system.addForce(residual)
            else:
                self.txt.write("WARNING: this OpenMM has no CustomVolumeForce, the correction of %g kJ/mol nm^3 divided by the volume of the box is not applied.\n" %
                               self.ljpme_residual)

    def add_bonded_forces(self):
        self.bonds      = []
        self.bond_force = None
        # A bond can be in two forces, for instance the harmonic bonds and
        # their constants (HARMONIC_BONDS_ENERGY), but is one bond
        bondsFound      = set()
        cbfname = 'CustomBondForce'
        hbfname = 'HarmonicBondForce'
        # pairs without constraints
        atms = []
        for a in self.topology.atoms():
            atms.append(a)
            if self.debug:
                self.txt.write("DBG: Atom %d %s residue %d\n" % ( a.index, a.name, a.residue.index ) )

        for bond_force in self.system.getForces():
            if bond_force.getName() in [ cbfname, hbfname ]:
                if self.verbose:
                    self.txt.write("Found %s\n" % bond_force.getName())
                if cbfname == bond_force.getName():
                    mybond_name = "AlexandriaBonds"
                    for i in range(bond_force.getNumGlobalParameters()):
                        param = bond_force.getGlobalParameterName(i)
                        # Analyze the parameter
                        if param.startswith("pot-"):
                            mybond_name = param[4:]
                            self.txt.write("Found CustomBondForce %s\n" % mybond_name)
                    bond_force.setName(mybond_name)

                self.count_forces("Add Bondeds")
                self.add_force_group(bond_force, False)
                for bond_index in range(bond_force.getNumBonds()):
                    # Retrieve atoms (and parameters but we just want the bonds now).
                    bondinfo = bond_force.getBondParameters(bond_index)
                    if self.debug:
                        self.txt.write("DBG: bond %s %d %s %d" %
                                       ( atms[bondinfo[0]].name, bondinfo[0],
                                         atms[bondinfo[1]].name, bondinfo[1] ) )
                        for kk in range(2, len(bondinfo)):
                            self.txt.write(" bondinfo[%d] %s" % ( kk, str(bondinfo[kk]) ) )
                        self.txt.write("\n")
                    if not ( bondinfo[0], bondinfo[1] ) in bondsFound:
                        bondsFound.add(( bondinfo[0], bondinfo[1] ))
                        self.bonds.append((bondinfo[0], bondinfo[1]))
                self.bond_force = bond_force
        # pairs with constraints
        for index in range(self.system.getNumConstraints()):
            iatom, jatom, _ = self.system.getConstraintParameters(index)
            self.bonds.append((iatom, jatom))
        self.angles     = []
        for b1 in self.bonds:
            for b2 in self.bonds:
                if b1[0] == b2[0] and b1[1] < b2[1]:
                    self.angles.append(( b1[1], b1[0], b2[1] ))
                elif b1[0] == b2[1] and b1[1] < b2[0]:
                    self.angles.append(( b1[1], b1[0], b2[0] ))
                elif b1[1] == b2[0] and b1[0] < b2[1]:
                    self.angles.append(( b1[0], b1[1], b2[1] ))
                elif b1[1] == b2[1] and b1[0] < b2[0]:
                    self.angles.append(( b1[0], b1[1], b2[0] ))
        if self.verbose:
            self.txt.write("There are %d angles\n" % len(self.angles))
        if self.debug:
            for b in self.bonds:
                self.txt.write("bond %d %d\n" % ( b[0], b[1] ))
            for a in self.angles:
                self.txt.write("angle %d %d %d\n" % ( a[0], a[1], a[2] ))

    def make_forces(self):
        # Create a new CustomNonbondedForce to mimic the direct space
        self.add_custom_forces()
        self.add_bonded_forces()
        # Printing details for many particle force from force field
        for g in self.forcefield.getGenerators():
            if isinstance(g, forcefield.CustomManyParticleGenerator):
                print(g.__dir__())
                self.txt.write("Many particle force detected in the force field. Following lines concern this force:\n")
                self.txt.write(f"This is the global C9 parameter {g.globalParams['C9']}\n")
                self.txt.write(f"This is the permutation mode index {g.permutationMode}\n")
                self.txt.write(f"This is the particle per set number {g.particlesPerSet}\n")
                self.txt.write(f"This is the bond cutoff {g.bondCutoff}\n")
                self.txt.write(f"Finally, this is the energy expression:  {g.energy}\n")
        for force in self.system.getForces():
            if (force.getName() in [ "CustomAngleForce", "HarmonicAngleForce" ] and
                0 == force.getNumAngles()):
                self.del_force(force)
            elif (force.getName() in [ "RBTorsionForce", "PeriodicTorsionForce" ] and
                  0 == force.getNumTorsions()):
                self.del_force(force)
            elif force.getName() == "CMMotionRemover":
                force.setFrequency(self.sim_params.getInt('commremovalFrequency', 10))
                if force.getFrequency() <= 0:
                    self.del_force(force)

    def print_force_settings(self):
        for force in self.system.getForces():
            self.txt.write("----------------------------\n")
            self.txt.write("%s Group: %d, PBC: %s\n" % ( force.getName(),
                                                         force.getForceGroup(),
                                                         str(force.usesPeriodicBoundaryConditions())))
            if hasattr(force, 'getEnergyFunction'):
                self.txt.write('Expression {0}\n'.format(force.getEnergyFunction()))
            if hasattr(force, 'getNumPerBondParameters') and hasattr(force, 'getPerBondParameterName'):
                self.txt.write('Parameters {0}\n'.format(', '.join([force.getPerBondParameterName(i) for i in range(force.getNumPerBondParameters())])))
            if hasattr(force, 'getNumPerParticleParameters'):
                self.txt.write("Parameter")
                for i in range(force.getNumPerParticleParameters()):
                    self.txt.write(" %d %s" % ( i, force.getPerParticleParameterName(i)))
                self.txt.write("\n")
            if hasattr(force, 'getNonbondedMethod'):
                self.txt.write('NonbondedMethod {0}\n'.format(force.getNonbondedMethod()))
            if hasattr(force, 'getCutoffDistance'):
                self.txt.write('Cutoff {0}\n'.format(force.getCutoffDistance()))
            if hasattr(force, 'getUseSwitchingFunction'):
                self.txt.write('SwitchingFunction {0}\n'.format(force.getUseSwitchingFunction()))
            if hasattr(force, 'getSwitchingDistance'):
                self.txt.write('SwitchingDistance {0}\n'.format(force.getSwitchingDistance ()))
            if hasattr(force, "getUseDispersionCorrection"):
                self.txt.write('Dispersion Correction {0}\n'.format(force.getUseDispersionCorrection()))
            if hasattr(force, "getReciprocalSpaceForceGroup"):
                self.txt.write('Reciprocal Force Group {0}\n'.format(force.getReciprocalSpaceForceGroup()))
            if hasattr(force, "getUseLongRangeCorrection"):
                self.txt.write('UseLongRangeCorrection {0}\n'.format(force.getUseLongRangeCorrection()))
            if hasattr(force, "getReactionFieldDielectric"):
                self.txt.write("Reaction Field Epsilon {0}\n".format(force.getReactionFieldDielectric()))
            if hasattr(force, "getNumBonds"):
                self.txt.write("Number of bonds/pairs %d\n" % ( force.getNumBonds() ) )
            if hasattr(force, "getNumParticles"):
                self.txt.write("Number of particles %d\n" % force.getNumParticles())
                if self.debug:
                    for i in range(force.getNumParticles()):
                        self.txt.write("Atom %d params: %s\n" % ( i, str(force.getParticleParameters(i)) ) )
            if hasattr(force, "getNumAngles"):
                self.txt.write("Number of angles %d\n" % ( force.getNumAngles()))
        self.txt.write("----------------------------\n")

    def set_platform(self):
        # GPU/CPU platform
        platform            = self.sim_params.getStr("usePlatform")
        available_platforms = [Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())]
        if platform in available_platforms:
            self.txt.write(f"Requested platform {platform} found.\n")
        else:
            self.txt.write(f"Requested platform {platform} not found. Looking through available alternatives...\n")
            for alternative_platform in ["CUDA", "OpenCL", "CPU", "Reference"]:
                alternative_found = False
                if alternative_platform in available_platforms:
                    platform = alternative_platform
                    self.txt.write(f"Alternative platform {platform} found.\n")
                    alternative_found = True
                    break
            if not alternative_found:
                sys.exit("Found no suitable platform to carry out computations. Exiting...\n")
        self.platform = Platform.getPlatformByName(platform)
        self.txt.write(f"Using OpenMM version {self.platform.getOpenMMVersion()} on platform {self.platform.getName()}.\n")
        # platform precison
        available_properties = self.platform.getPropertyNames()
        for property, alternative_values in [('Precision', ['double', 'single', 'mixed'])]:
            if f"use{property}" in self.sim_params.params:
                if property in available_properties:
                    value = self.sim_params.getStr(f"use{property}")
                    self.platform.setPropertyDefaultValue(property, value)
                    self.txt.write(f"Requested platform property {property} set to default value {value}.\n")
                else:
                    self.txt.write(f"Property {property} does not exist for platform {self.platform.getName()}.\n")
        # summary of properties
        if self.debug:
            for property in available_properties:
                value = self.platform.getPropertyDefaultValue(property)
                self.txt.write("Property %s value %s\n" % ( property, str(value) ))

    def set_algorithms(self):
        #### Thermostat / Barostat ####
        if self.nonbondedMethod != NoCutoff:
            if self.sim_params.getBool('useMonteCarloBarostat'):
                if self.verbose:
                    self.txt.write("Monte Carlo Barostat will be used.\n")
                self.system.addForce(MonteCarloBarostat(self.sim_params.getFloat('pressure'),
                                                        self.temperature_c,
                                                        self.sim_params.getInt('barostatInterval')))
            elif self.sim_params.getBool('useMonteCarloAnisotropicBarostat'):
                self.system.addForce(MonteCarloAnisotropicBarostat(self.pressvec,self.temperature_c,self.scaleX,self.scaleY,self.scaleZ,self.sim_params.getInt('barostatInterval')))
                if self.verbose:
                    self.txt.write(f"Monte Carlo ANISOTROPIC Barostat will be used. The dimensions that can change are: X = {self.scaleX} Y = {self.scaleY} Z = {self.scaleZ}\n")
        if self.useAndersenThermostat:
            self.system.addForce(AndersenThermostat(self.temperature_c, self.AndersenCollFreq))
            if self.verbose:
                self.txt.write(f"Andersen thermostat will be used with temperature {self.temperature_c} and collision freq {self.AndersenCollFreq}.\n")

        #### Integrator ####
        temperature_s = self.sim_params.getFloat('temperature_s')*kelvin
        friction_c    = self.sim_params.getFloat('friction_c')
        friction_s    = self.sim_params.getFloat('friction_s')
        integrator    = self.sim_params.getStr('integrator')
        if self.polarizable:
            if "DrudeNoseHooverIntegrator" == integrator:
                self.integrator = DrudeNoseHooverIntegrator(self.temperature_c*kelvin, 
                                                            friction_c/picosecond,
                                                            temperature_s*kelvin,
                                                            friction_s/picosecond,
                                                            self.dt*picosecond,
                                                            self.sim_params.getInt("chainLength", 1),
                                                            self.sim_params.getInt("numMTS", 1),
                                                            self.sim_params.getInt("numYoshidaSuzuki", 1))
                self.integrator.setMaxDrudeDistance(self.maxDrudeDist)
            elif "DrudeSCFIntegrator" == integrator:
                self.integrator = DrudeSCFIntegrator(self.dt)
                self.integrator.setDrudeTemperature(temperature_s)
                deftoler = self.integrator.getMinimizationErrorTolerance()
                newtoler = self.sim_params.getFloat('DrudeSCFTolerance', 1.0)
                self.txt.write("Default SCF error tolerance %g kJ/mol/nm, setting it to %g kJ/mol/nm\n" %
                               (self.get_value(deftoler), newtoler) )
                self.integrator.setMinimizationErrorTolerance(newtoler)
                # This one does not support setMaxDrudeDistance
            else:
                dli = "DrudeLangevinIntegrator"
                if dli != integrator:
                    self.txt.write("Unsupported integrator %s for polarizable system, will use %s instead\n"
                                   % ( integrator, dli ))
                self.integrator = DrudeLangevinIntegrator(self.temperature_c, friction_c, temperature_s,
                                                          friction_s, self.dt)
                self.integrator.setMaxDrudeDistance(self.maxDrudeDist)
            if self.useAndersenThermostat and not "DrudeSCFIntegrator" == integrator:
                self.txt.write("Andersen thermostat will be turned off since %s contains a built-in thermostat.\n"
                               % self.integrator)
                self.useAndersenThermostat = False
        else:
            nhi = "NoseHooverIntegrator"
            if nhi != integrator:
                self.txt.write("Unsupported integrator %s for non-polarizable system, will use %s instead\n"
                               % ( integrator, nhi ))
            self.integrator = NoseHooverIntegrator(self.temperature_c, friction_c, self.dt,
                                                   self.sim_params.getInt("chainLength", 1),
                                                   self.sim_params.getInt("numMTS", 1),
                                                   self.sim_params.getInt("numYoshidaSuzuki", 1))

        # Print some stuff yey.
        if self.verbose:
            self.txt.write("Core Temperature %g\n" % self.temperature_c)
            if self.polarizable:
                self.txt.write("Drude Temperature %g\n" % self.get_value(self.integrator.getTemperature()))
            self.txt.write("Integration time step %g\n" % self.get_value(self.integrator.getStepSize()))

    def compute_dipole(self)->list:
        positions = self.simulation.context.getState(getPositions=True).getPositions()
        dip = [ 0, 0, 0 ]
        enm2Debye = 48.0321
        for index in range(self.system.getNumParticles()):
            for m in range(3):
                dip[m] += self.get_value(positions[index][m]) * self.charges[index] * enm2Debye
        self.txt.write("\nDipole [ %g %g %g ] total %g\n" % ( dip[0], dip[1], dip[2],
                                                              math.sqrt(dip[0]**2+dip[1]**2+dip[2]**2)))
        return dip

    def init_simulation(self):
        #### Simulation setup ####
        self.simulation = Simulation(self.topology, self.system, self.integrator, self.platform)
        self.simulation.context.setPositions(self.positions)
        if self.debug:
            self.txt.write(f"number of particles (incl. drudes):  {self.system.getNumParticles()}\n")
            for position in self.positions:
                self.txt.write("%10.5f  %10.5f  %10.5f\n" % ( self.get_value(position[0]), self.get_value(position[1]), self.get_value(position[2]) ))
        # The custom forces compute the direct space part with the Ewald
        # parameter that OpenMM is expected to use in reciprocal space
        if not self.useOpenMMForce and self.nonbondedMethod in [ PME, LJPME ]:
            alphas = { "PME": self.nonbondedforce.getPMEParametersInContext(self.simulation.context)[0] }
            if self.nonbondedMethod == LJPME:
                alphas["LJPME"] = self.nonbondedforce.getLJPMEParametersInContext(self.simulation.context)[0]
            for method, alpha in alphas.items():
                if abs(alpha-self.alphaPME) > 1e-8*self.alphaPME:
                    sys.exit("The Ewald parameter of OpenMM for %s, %g/nm, differs from that of the custom forces, %g/nm" %
                             ( method, alpha, self.alphaPME ))

    def update_positions(self):
        #### Set positions of shell system to almost zero) ####
        #### the shell displacement is necessary for the LJPME to work, otherwise an error is thrown:
        #### simtk.openmm.OpenMMException: Particle coordinate is nan
        pos = list(self.modeller.positions)
        drude_force = next(f for f in self.system.getForces() if isinstance(f, DrudeForce))
        # The same displacements in each run if shellSeed is given
        seed   = self.sim_params.getInt('shellSeed', 0)
        random = np.random.default_rng(seed) if seed > 0 else np.random.default_rng()
        for i in range(drude_force.getNumParticles()):
            drude, parent, *_   = drude_force.getParticleParameters(i)
            r_s                 = random.random()*(self.maxDrudeDist-0.001) + 0.001
            theta_s             = random.random()*np.pi
            phi_s               = random.random()*np.pi*2
            pos[drude]          = Vec3(pos[parent].x + r_s*np.sin(theta_s)*np.cos(phi_s),
                                       pos[parent].y + r_s*np.sin(theta_s)*np.sin(phi_s),
                                       pos[parent].z + r_s*np.cos(theta_s))
        self.positions          = pos
        self.modeller.positions = pos

    def remove_unused_forces(self):
        if not self.useOpenMMForce and not self.nonbondedMethod in [ PME, LJPME ]:
            # Remove the default Non-Bonded with OpenMM
            self.txt.write("Will remove standard (OpenMM) NonBondedForce\n")
            self.del_force(self.nonbondedforce, False)

    def update_forces(self):
        for myforce in self.system.getForces():
            if myforce.getName() in self.fgnumber and not myforce.getName() in [ "CMMotionRemover", "MonteCarloAnisotropicBarostat", "MonteCarloBarostat" ]:
                if hasattr(myforce, "updateParametersInContext"):
                    if self.verbose:
                        self.txt.write("Will update force settings %s\n" % myforce.getName())
                    myforce.updateParametersInContext(self.simulation.context)

    def dhvap(self, epot:float)->float:
        if None == self.emonomer:
            return None
        nmol    = self.topology.getNumResidues()
        relener = epot/nmol - self.emonomer
        kB      = 1.380649e-23 * 6.02214e23 / 1000
        return kB*self.temperature_c - relener

    def dump_forces(self):
        self.txt.write("DBG: Checking spurious energies\n")
        for force in self.system.getForces():
            fcname   = force.getName()
            fgnumber = force.getForceGroup()
            self.txt.write("DBG: Force %s number %d\n" % ( fcname, fgnumber ))
        for group in range(16):
            eterm = self.simulation.context.getState(getEnergy=True, groups=(1 << group)).getPotentialEnergy()/unit.kilojoule_per_mole
            self.txt.write('DBG: group %2d energy %16.4f kJ/mol\n' % (group, eterm))

    def print_energy(self, title:str):
        self.txt.write("\n%s:\n" % title)
        etot = 0.0
        self.count_forces("Print energy")
        if self.verbose:
            for myforce in self.system.getForces():
                self.txt.write("%s\n" % myforce.getName())
        epme = 0
        for group in self.force_group:
            eterm = self.simulation.context.getState(getEnergy=True, groups=(1 << group)).getPotentialEnergy()/unit.kilojoule_per_mole
            etot += eterm
            self.txt.write('%-40s %2d %16.8f kJ/mol\n' % (self.force_group[group], group, eterm))
        self.potE = self.simulation.context.getState(getEnergy=True).getPotentialEnergy()/unit.kilojoule_per_mole
        ener_diff = self.potE-etot
        self.txt.write('Potential energy = %.5f kJ/mol.' % self.potE )
        if True or (self.potE != 0 and abs(ener_diff)/abs(self.potE) >= 1e-4):
            self.txt.write(' WARNING: potE-etot %.5f\n' % (ener_diff))
            self.dump_forces()
        else:
            self.txt.write("\n")
        if None != self.emonomer:
            nmol = self.topology.getNumResidues()
            einter = self.potE - nmol*self.emonomer
            self.txt.write('Interaction energy for %d-mer %g\n' % ( nmol, einter ))
            self.txt.write('Delta H vap %g kJ/mol\n' % ( self.dhvap(self.potE) ) )
        self.txt.flush()

    def potential_energy(self)->float:
        return self.potE

    def minimize_energy(self, maxIter:int)->float:
        #### Minimize energy ####
        enertol = Quantity(value=1e-8, unit=kilojoule/(nanometer*mole))
        self.txt.write("\nPerforming energy minimization with force tolerance %s " % ( str(enertol)))
        if maxIter == 0:
            self.txt.write("until convergence.\n")
        else:
            self.txt.write("and maxIter = %d.\n" % maxIter)
        self.simulation.minimizeEnergy(tolerance=enertol, maxIterations=maxIter)
        return self.simulation.context.getState(getEnergy=True).getPotentialEnergy()/unit.kilojoule_per_mole

    def set_positions(self, positions:list):
        oldpos = self.get_positions()
        if len(oldpos) != len(positions):
            sys.exit("System has %d coordinates, but you are trying to set %d" % ( len(oldpos), len(positions )))
        self.simulation.context.setPositions(positions)

    def get_positions(self)->list:
        return self.simulation.context.getState(getPositions=True).getPositions()

    def get_residue_positions(self, resnr:int)->list:
        allpos = self.get_positions()
        respos = []
        for res in self.topology.residues():
            if res.index == resnr:
                for atom in res.atoms():
                    respos.append(allpos[atom.index])

        return respos

    def minimize_shells(self, maxiter:int=1000)->float:
        # Store atom masses
        oldmass = {}
        for res in self.topology.residues():
            for atom in res.atoms():
                if atom.element:
                    oldmass[atom.index] = self.system.getParticleMass(atom.index)
                    self.system.setParticleMass(atom.index, 0)
        # Compute energy after just minimizing shells
        ener = self.minimize_energy(maxiter)
        if self.verbose:
            self.txt.write("Energy after minimizing shells %g" % ener)
        # Restore atom masses
        for res in self.topology.residues():
            for atom in res.atoms():
                if atom.element:
                    self.system.setParticleMass(atom.index, oldmass[atom.index])
        return ener

    def equilibrate(self, constantVolume:bool=False):
        ensemble  = "NpT"
        frequency = self.sim_params.getInt('barostatInterval')
        for force in self.system.getForces():
            if force.getName() in [ "MonteCarloAnisotropicBarostat", "MonteCarloBarostat" ]:
                if constantVolume:
                    # Set frequency to more than the number of steps
                    force.setFrequency(self.equilibrationSteps + 1)
                    ensemble = "NVT"
                else:
                    force.setFrequency(frequency)

        self.txt.write('\n%s equilibration for %d steps at T = %g K.\n' %
                       ( ensemble, self.equilibrationSteps, self.temperature_c) )
        self.simulation.context.setVelocitiesToTemperature(self.temperature_c)
        self.simulation.step(self.equilibrationSteps)

    def production(self):
        simtime = self.sim_params.getFloat('dt')*self.sim_params.getInt('steps')
        self.txt.write('\nSimulating %g ps at %g K...\n' % (simtime, self.temperature_c ))
        if None != self.dataReporter:
            self.simulation.reporters.append(self.dataReporter)
        if None != self.pdbReporter:
            self.simulation.reporters.append(self.pdbReporter)
        if None != self.xtcReporter:
            self.simulation.reporters.append(self.xtcReporter)
        if None != self.chkReporter:
            self.simulation.reporters.append(self.chkReporter)
        self.simulation.currentStep = 0
        self.simulation.step(self.steps)

    def setup(self):
        self.set_params()
        self.start_output()
        self.make_system()
        self.set_algorithms()
        self.set_platform()
        self.init_forces()
        self.get_parameter_indices()
        self.make_forces()
        if not self.useOpenMMForce:
            for cnbname in [ "custom_vdw", "custom_coulomb" ]:
                if hasattr(self, cnbname):
                    self.add_customnb_excls(getattr(self, cnbname))
        self.add_pme_excl_correction()
        self.remove_unused_forces()
        self.print_force_settings()
        self.init_simulation()
        self.update_forces()
        if self.verbose:
            self.print_force_settings()
        self.print_energy("Initial energies")

    def minimize(self, maxIter:int=0)->float:
        epot = self.minimize_energy(maxIter)
        self.print_energy("After minimization")
        return epot

    def write_coordinates(self, outfile:str):
        format = outfile[-3:]
        with open(outfile, "w") as outf:
            pbc = False
            if self.nonbondedMethod != NoCutoff:
                vecs = self.simulation.context.getState().getPeriodicBoxVectors()
                self.topology.setPeriodicBoxVectors(vecs)
                pbc = True
            positions = self.simulation.context.getState(getPositions=True, enforcePeriodicBox=pbc, getParameters=True).getPositions()
            if "pdb" == format:
                self.pdb.writeFile(self.topology, positions, outf)
            elif "xyz" == format:
                write_xyz(outf, self.topology, positions)
            else:
                write_sdf(outf, self.topology, positions, self.charges, self.bonds, self.my_shell, self.debug)

    def run(self):
        self.setup()
        # load previous state; no equilibration
        if self.chkReporter and self.chkfile and os.path.isfile(self.chkfile):
            with open(self.chkfile, 'rb') as chk:
                self.simulation.context.loadCheckpoint(chk.read())
            self.simulation.context.reinitialize(preserveState=True)
            self.print_energy("After loading checkpoint")
        # start fresh; start by equilibration
        else:
            self.minimize(maxIter=self.minimizationSteps)
            self.equilibrate(constantVolume=True)
            self.equilibrate(constantVolume=False)
            self.print_energy("After equilibration")
        # reset time (former outputs will be overwritten anyway)
        self.simulation.context.setTime(0.0)
        # finally, run production
        self.production()
        self.print_energy("After production")

    #############################################################
    #                  U T I L I T I E S                        #
    #############################################################
    def act_charges(self)->str:
        # Return all charges in ACT order, that is
        # Core Shell Core Shell Vsite Core Shell etc.
        charges = ""
        if self.polarizable:
            for i in range(len(self.charges)):
                if i in self.cores:
                    charges += " " + str(self.charges[i])
                    # Check whether there is a shell
                    if i in self.my_shell:
                        charges += " " + str(self.charges[self.my_shell[i]])
                elif not i in self.shells:
                    # We found something that is neither core nor shell.
                    # Likely a vsite.
                    charges += " " + str(self.charges[i])

        else:
            for i in range(len(self.charges)):
                charges += " " + str(self.charges[i])
        return charges

    def log_to_xvg(self, xvg:str, ytargets:list):
        if None == self.enefile or not os.path.exists(self.enefile):
            print("Could not find any log file")
        else:
            xtarget  = "Time (ps)"
            ix = -1
            iy = []
            with open(xvg, "w") as outf:
                outf.write("@ xaxis label \"%s\"\n" % xtarget)
                with open(self.enefile, "r") as inf:
                    for line in inf:
                        words = line.strip().split(";")
                        if line.find("#") >= 0:
                            for i in range(len(words)):
                                if words[i].find(xtarget) >= 0:
                                    ix = i
                                else:
                                    for j in range(len(ytargets)):
                                        if words[i].find(ytargets[j]) >= 0:
                                            iy.append(i)
                        elif ix >= 0 and len(iy) > 0:
                            try:
                                outf.write("%10g" % float(words[ix]))
                                for ii in iy:
                                    outf.write("  %10g" % (float(words[ii])))
                                outf.write("\n")
                            except ValueError:
                                print("Incomprehensible line in ene_file %s" % self.enefile)

    def log_to_average(self, ytargets:dict)->dict:
        if None == self.enefile or not os.path.exists(self.enefile):
            print("Could not find any log file")
            return []
        else:
            myaver  = {}
            for i in ytargets.keys():
                myaver[i] = 0
            naver   = 0
            xtarget = "Time (ps)"
            ix      = -1
            iy      = {}
            iy_rev  = {}
            with open(self.enefile, "r") as inf:
                for line in inf:
                    words = line.strip().split(";")
                    if line.find("#") >= 0:
                        for i in range(len(words)):
                            if words[i].find(xtarget) >= 0:
                                ix = i
                            else:
                                for j in ytargets.keys():
                                    if words[i].find(ytargets[j]) >= 0:
                                        iy[j]     = i
                                        iy_rev[i] = j
                    elif ix >= 0 and len(iy.keys()) > 0:
                        try:
                            for ii in iy.keys():
                                myaver[iy_rev[iy[ii]]] += float(words[iy[ii]])
                            naver += 1
                        except ValueError:
                            print("Incomprehensible line in ene_file %s" % self.enefile)
            if naver > 0:
                for i in myaver.keys():
                    myaver[i] /= naver
            return myaver

if __name__ == "__main__":
    pass

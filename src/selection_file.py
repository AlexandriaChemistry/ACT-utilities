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
The selection files of ACT, which alexandria reads with the option -sel.

Each line has the name of a compound and its data set, Train, Test or
Ignore, separated by a vertical bar. The monomers of a dimer are separated
by a hash symbol. An optional third field is the weight of the compound in
the training, a number that is zero or larger: the compound counts as if it
were in its data set that many times, see the manual of ACT. Without the
field the weight is one, and a compound with weight zero is ignored:

    water#ethanol|Test
    water#water|Train|50
    ethanol#ethanol|Train|2.5

The scripts of ACT-utilities read and write selection files with this
module, such that all of them treat the lines as alexandria does (MolSelect
in ACT) and none of them loses the weights.
"""

import math, random, re, sys

## The data sets, as alexandria names them
TRAIN  = "Train"
TEST   = "Test"
IGNORE = "Ignore"
DATASETS = ( TRAIN, TEST, IGNORE )

## A weight in a selection file: a decimal number, with or without exponent,
## in the digits 0 to 9 only, as alexandria reads it
WEIGHT_PATTERN = re.compile(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?\Z")

class SelectionError(ValueError):
    """A selection file that cannot be used, e.g. a weight that is not a number"""

class SelectionEntry:
    """One compound of a selection: its name, data set and weight"""

    def __init__(self, name:str, dataset:str=TRAIN, weight:float=1.0):
        if dataset not in DATASETS:
            raise SelectionError("Unknown data set '%s' for %s" % ( dataset, name ))
        self.name    = name
        self.dataset = dataset
        self.weight  = check_weight(weight, name)

    def is_dimer(self)->bool:
        return "#" in self.name

    def monomers(self)->list:
        """The compounds of a dimer, or the compound itself"""
        return self.name.split("#")

    def line(self)->str:
        """The line of this compound in a selection file, without the end of line"""
        return selection_line(self.name, self.dataset, self.weight)

    def __eq__(self, other):
        return (isinstance(other, SelectionEntry) and self.name == other.name and
                self.dataset == other.dataset and self.weight == other.weight)

    def __repr__(self):
        return "SelectionEntry(%r, %r, %r)" % ( self.name, self.dataset, self.weight )

def check_weight(weight, name:str="")->float:
    """
    Return the weight of a compound as a number, raise a SelectionError if
    it is not a finite number that is zero or larger
    """
    value = math.nan
    if isinstance(weight, str):
        # A decimal number, as alexandria reads it, with white space around it
        if WEIGHT_PATTERN.match(weight.strip()):
            value = float(weight)
    elif isinstance(weight, (int, float)) and not isinstance(weight, bool):
        value = float(weight)
    if not math.isfinite(value) or value < 0:
        raise SelectionError("The weight '%s'%s is not a number that is zero or larger" %
                             ( str(weight), (" of " + name) if name else "" ))
    return value

def format_weight(weight:float)->str:
    """The weight as it is written in a selection file: 50 and not 50.0"""
    value = check_weight(weight)
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return repr(value)

def selection_line(name:str, dataset:str=TRAIN, weight:float=1.0)->str:
    """
    A line of a selection file, without the end of line. The weight is
    only written if it is not one, such that programs that do not know
    about weights read the files without them as before.
    """
    if dataset not in DATASETS:
        raise SelectionError("Unknown data set '%s' for %s" % ( dataset, name ))
    if check_weight(weight, name) == 1.0:
        return "%s|%s" % ( name, dataset )
    return "%s|%s|%s" % ( name, dataset, format_weight(weight) )

def parse_selection(lines, source:str="selection", messages=sys.stderr)->list:
    """
    The compounds of the lines of a selection file, as alexandria reads
    them: a line needs two or three fields, a name and a data set of more
    than one character, and a known data set, other lines are skipped with a
    message. A compound with weight zero gets the data set Ignore, with a
    message, and so does a compound with a weight that is not a number, not
    finite or negative, with a warning.
    @param lines    The lines
    @param source   The name of the file, for the messages
    @param messages Where the messages go, None for nowhere
    @return A list of SelectionEntry, in the order of the lines
    """
    def tell(text:str):
        if messages is not None:
            messages.write(text + "\n")

    entries = []
    for number, raw in enumerate(lines, start=1):
        line = raw.rstrip("\r\n")
        if len(line.strip()) == 0:
            continue
        fields = line.split("|")
        # A bar at the end of the line does not start a field, as in alexandria
        if len(fields) > 1 and fields[-1] == "":
            fields.pop()
        if len(fields) not in ( 2, 3 ) or len(fields[0]) <= 1 or len(fields[1]) <= 1:
            tell("Invalid line '%s' in selection file %s" % ( line, source ))
            continue
        name, dataset = fields[0], fields[1]
        if dataset not in DATASETS:
            tell("Unknown status '%s' for molecule %s on line %d in file %s" %
                 ( dataset, name, number, source ))
            continue
        weight = 1.0
        if len(fields) == 3:
            try:
                weight = check_weight(fields[2], name)
            except SelectionError:
                # Not used, rather than used with a weight that was not meant
                tell("Warning: the weight '%s' of %s in selection file %s is not a number that is zero or larger, it is ignored instead of used for %s" %
                     ( fields[2], name, source, dataset ))
                weight  = 1.0
                dataset = IGNORE
            if weight == 0 and dataset != IGNORE:
                tell("The weight of %s in selection file %s is zero, it is ignored instead of used for %s" %
                     ( name, source, dataset ))
                dataset = IGNORE
        entries.append(SelectionEntry(name, dataset, weight))
    return entries

def read_selection(filename:str, messages=sys.stderr)->list:
    """
    Read a selection file, see parse_selection
    @return A list of SelectionEntry, in the order of the file
    """
    with open(filename, "r", encoding="utf-8") as inf:
        return parse_selection(inf, filename, messages)

def write_selection(filename:str, entries)->int:
    """
    Write a selection file
    @param filename The file
    @param entries  The compounds, each a SelectionEntry
    @return The number of lines written
    """
    nline = 0
    with open(filename, "w", encoding="utf-8") as outf:
        for entry in entries:
            outf.write(entry.line() + "\n")
            nline += 1
    return nline

def selected_names(entries, datasets=( TRAIN, TEST ))->list:
    """The names of the compounds in these data sets, in the order of the selection"""
    return [ entry.name for entry in entries if entry.dataset in datasets ]

def reshuffle(entries, train_fraction:float, rng=random)->list:
    """
    Assign the compounds that are used to the training set with this
    probability and to the test set otherwise. The compounds keep their
    weights, and those that are ignored stay ignored.
    @param entries        The compounds, each a SelectionEntry
    @param train_fraction The probability of the training set
    @param rng            The random number generator, with uniform()
    @return A new list of SelectionEntry in the same order
    """
    shuffled = []
    for entry in entries:
        dataset = entry.dataset
        if dataset != IGNORE:
            dataset = TRAIN if rng.uniform(0, 1) < train_fraction else TEST
        shuffled.append(SelectionEntry(entry.name, dataset, entry.weight))
    return shuffled

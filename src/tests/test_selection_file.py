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
Tests of the selection files of ACT with the optional weight of a compound,
see https://github.com/AlexandriaChemistry/ACT/issues/1569: the module
selection_file reads and writes them as alexandria does, and the script
reshuffle_selection keeps the weights.
"""

import io, os, random, shutil, subprocess, sys, tempfile, unittest

testDir = os.path.dirname(os.path.abspath(__file__))
srcDir  = os.path.dirname(testDir)
sys.path.insert(0, srcDir)

import selection_file as sf

class SelectionFileTest(unittest.TestCase):

    def parse(self, text:str):
        """ Return the entries and the messages """
        messages = io.StringIO()
        entries  = sf.parse_selection(text.splitlines(keepends=True), "test.dat", messages)
        return entries, messages.getvalue()

    def test_without_weights(self):
        entries, messages = self.parse("water#ethanol|Test\nwater#water|Train\nethanol|Ignore\n")
        self.assertEqual("", messages)
        self.assertEqual([ sf.SelectionEntry("water#ethanol", sf.TEST),
                           sf.SelectionEntry("water#water", sf.TRAIN),
                           sf.SelectionEntry("ethanol", sf.IGNORE) ], entries)
        for entry in entries:
            self.assertEqual(1.0, entry.weight)
        self.assertTrue(entries[0].is_dimer())
        self.assertEqual([ "water", "ethanol" ], entries[0].monomers())
        self.assertFalse(entries[2].is_dimer())
        self.assertEqual([ "ethanol" ], entries[2].monomers())

    def test_weights(self):
        # The example of the issue, numbers with an exponent and white space
        entries, messages = self.parse("water_lg#water_lg|Train|50\n"
                                       "water#ethanol|Train\n"
                                       "ethanol#ethanol|Test| 2.5e-1 \n"
                                       "methanol|Train|1.0\r\n"
                                       "methane|Train|.5\n"
                                       "ethane|Train|\n")
        self.assertEqual("", messages)
        self.assertEqual([ 50.0, 1.0, 0.25, 1.0, 0.5, 1.0 ], [ e.weight for e in entries ])
        self.assertEqual([ sf.TRAIN, sf.TRAIN, sf.TEST, sf.TRAIN, sf.TRAIN, sf.TRAIN ],
                         [ e.dataset for e in entries ])
        self.assertEqual("water_lg#water_lg", entries[0].name)

    def test_zero_weight_is_ignored(self):
        entries, messages = self.parse("water|Train|0\nethanol|Test|0.0\nmethanol|Train|2\nmethane|Ignore|0\n")
        self.assertEqual([ sf.IGNORE, sf.IGNORE, sf.TRAIN, sf.IGNORE ], [ e.dataset for e in entries ])
        # A message for each compound that was meant to be used
        self.assertEqual(2, messages.count("is zero, it is ignored"))
        self.assertIn("water", messages)
        self.assertIn("ethanol", messages)
        self.assertNotIn("methane", messages)
        self.assertEqual([ "methanol" ], sf.selected_names(entries))

    def test_wrong_weight(self):
        # A compound with a weight that alexandria cannot read is ignored,
        # with a warning. Also digits of another script, that Python takes
        # for a number.
        for weight in [ "-1", "-0.5", "abc", "2x", "1,5", "nan", "inf", " ", "1 2", "0x10", "1_0", "\u0661" ]:
            with self.subTest(weight=weight):
                entries, messages = self.parse("water|Train\nethanol|Train|%s\nmethanol|Test|%s\nmethane|Train|2\n" %
                                               ( weight, weight ))
                self.assertEqual([ sf.SelectionEntry("water", sf.TRAIN), sf.SelectionEntry("ethanol", sf.IGNORE),
                                   sf.SelectionEntry("methanol", sf.IGNORE), sf.SelectionEntry("methane", sf.TRAIN, 2) ],
                                 entries)
                self.assertEqual([ "water", "methane" ], sf.selected_names(entries))
                # The compound, its weight and what it was meant for are told
                self.assertEqual(2, messages.count("Warning: the weight"))
                self.assertIn("the weight '%s' of ethanol in selection file test.dat" % weight, messages)
                self.assertIn("it is ignored instead of used for Train", messages)
                self.assertIn("it is ignored instead of used for Test", messages)
        # A weight that a program gives is not written if it cannot be used
        for weight in [ -1, float("nan"), float("inf"), None, "x", True ]:
            with self.assertRaises(sf.SelectionError, msg=repr(weight)):
                sf.SelectionEntry("water", sf.TRAIN, weight)

    def test_invalid_lines_are_skipped(self):
        # As alexandria: lines without a data set, with more than three
        # fields, with an unknown data set or a name of one character
        entries, messages = self.parse("water|Train\n"
                                       "ethanol\n"
                                       "methanol|Train|2|3\n"
                                       "methane|Maybe\n"
                                       "x|Train\n"
                                       "\n"
                                       "ethane|Test\n")
        self.assertEqual([ "water", "ethane" ], [ e.name for e in entries ])
        self.assertEqual(3, messages.count("Invalid line"))
        self.assertEqual(1, messages.count("Unknown status 'Maybe' for molecule methane on line 4"))
        with self.assertRaises(sf.SelectionError):
            sf.SelectionEntry("water", "Maybe")
        # No messages on request
        self.assertEqual(1, len(sf.parse_selection([ "water|Train", "ethanol" ], "test.dat", None)))

    def test_lines(self):
        self.assertEqual("water|Train", sf.selection_line("water"))
        self.assertEqual("water|Test", sf.selection_line("water", sf.TEST, 1))
        self.assertEqual("water_lg#water_lg|Train|50", sf.selection_line("water_lg#water_lg", sf.TRAIN, 50))
        self.assertEqual("water|Train|2.5", sf.SelectionEntry("water", sf.TRAIN, 2.5).line())
        self.assertEqual("water|Ignore|0", sf.selection_line("water", sf.IGNORE, 0))
        self.assertEqual("50", sf.format_weight(50.0))
        self.assertEqual("0.1", sf.format_weight(0.1))
        self.assertEqual("1e-05", sf.format_weight(1e-5))
        with self.assertRaises(sf.SelectionError):
            sf.selection_line("water", sf.TRAIN, -2)
        with self.assertRaises(sf.SelectionError):
            sf.selection_line("water", "train")

    def test_write_and_read(self):
        entries = [ sf.SelectionEntry("water_lg#water_lg", sf.TRAIN, 50),
                    sf.SelectionEntry("water#ethanol", sf.TEST),
                    sf.SelectionEntry("ethanol", sf.TRAIN, 1.0/3.0),
                    sf.SelectionEntry("methanol", sf.IGNORE, 1e-5),
                    sf.SelectionEntry("methane", sf.TRAIN, 1e20) ]
        workDir = tempfile.mkdtemp()
        try:
            selFile = os.path.join(workDir, "selection.dat")
            self.assertEqual(len(entries), sf.write_selection(selFile, entries))
            with open(selFile) as inf:
                lines = inf.read().splitlines()
            self.assertEqual("water_lg#water_lg|Train|50", lines[0])
            self.assertEqual("water#ethanol|Test", lines[1])
            # The same weights, to the last digit
            self.assertEqual(entries, sf.read_selection(selFile, None))
        finally:
            shutil.rmtree(workDir, ignore_errors=True)

    def test_reshuffle(self):
        entries = [ sf.SelectionEntry("mol%02d" % i, sf.TRAIN if i % 2 else sf.TEST, 1 + 0.5*(i % 3))
                    for i in range(40) ]
        entries.append(sf.SelectionEntry("ignored", sf.IGNORE, 4))
        shuffled = sf.reshuffle(entries, 0.3, random.Random(7))
        self.assertEqual([ e.name for e in entries ], [ e.name for e in shuffled ])
        self.assertEqual([ e.weight for e in entries ], [ e.weight for e in shuffled ])
        self.assertEqual(sf.IGNORE, shuffled[-1].dataset)
        ntrain = sum(1 for e in shuffled[:-1] if e.dataset == sf.TRAIN)
        ntest  = sum(1 for e in shuffled[:-1] if e.dataset == sf.TEST)
        self.assertEqual(40, ntrain + ntest)
        self.assertTrue(0 < ntrain < 40)
        # The same random numbers, the same selection
        self.assertEqual(shuffled, sf.reshuffle(entries, 0.3, random.Random(7)))
        # The input is not changed
        self.assertEqual(sf.TEST, entries[0].dataset)
        self.assertEqual(40, len(sf.selected_names(sf.reshuffle(entries, 1.0, random.Random(1)), [ sf.TRAIN ])))
        self.assertEqual(40, len(sf.selected_names(sf.reshuffle(entries, 0.0, random.Random(1)), [ sf.TEST ])))

class ReshuffleSelectionTest(unittest.TestCase):
    """ The script reshuffle_selection, from the source tree """

    script = os.path.join(srcDir, "reshuffle_selection.cmakein")

    def setUp(self):
        self.workDir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.workDir, ignore_errors=True)

    def run_script(self, text:str, extra:list=[]):
        """ Return the exit code, the entries written and the output """
        inFile  = os.path.join(self.workDir, "in.dat")
        outFile = os.path.join(self.workDir, "out.dat")
        with open(inFile, "w") as outf:
            outf.write(text)
        if os.path.exists(outFile):
            os.unlink(outFile)
        result = subprocess.run([ sys.executable, self.script, "-f", inFile, "-o", outFile ] + extra,
                                cwd=self.workDir, capture_output=True, text=True,
                                env=dict(os.environ, PYTHONPATH=srcDir))
        entries = sf.read_selection(outFile, None) if os.path.exists(outFile) else None
        return result.returncode, entries, result.stdout + result.stderr

    def test_keeps_weights(self):
        text = "".join([ "water#mol%02d|Train%s\n" % ( i, "" if i % 2 else "|%g" % ( 0.5*i + 2 ) )
                         for i in range(30) ])
        text += "ignored|Ignore|3\nzero|Train|0\n"
        before = sf.parse_selection(text.splitlines(), "in.dat", None)
        code, after, output = self.run_script(text, [ "-train", "0.5", "-seed", "3" ])
        self.assertEqual(0, code, output)
        self.assertEqual([ e.name for e in before ], [ e.name for e in after ])
        self.assertEqual([ e.weight for e in before ], [ e.weight for e in after ])
        self.assertEqual(15, sum(1 for e in after if e.weight != 1 and e.dataset != sf.IGNORE))
        # Dimers are kept: the hash symbol does not start a comment
        self.assertTrue(all(e.is_dimer() for e in after[:30]))
        ntrain = sum(1 for e in after if e.dataset == sf.TRAIN)
        ntest  = sum(1 for e in after if e.dataset == sf.TEST)
        self.assertEqual(30, ntrain + ntest)
        self.assertTrue(0 < ntrain < 30)
        self.assertEqual([ sf.IGNORE, sf.IGNORE ], [ e.dataset for e in after[30:] ])
        self.assertIn("with %d Train compounds out of 30" % ntrain, output)
        self.assertIn("2 compounds are ignored", output)
        # The same seed gives the same selection
        self.assertEqual(( 0, after ), self.run_script(text, [ "-train", "0.5", "-seed", "3" ])[:2])

    def test_wrong_weight_is_ignored(self):
        # As alexandria does: a warning, and the compound is not used
        code, after, output = self.run_script("water|Train|2\nethanol|Train|many\n", [ "-train", "1" ])
        self.assertEqual(0, code, output)
        self.assertEqual([ sf.SelectionEntry("water", sf.TRAIN, 2), sf.SelectionEntry("ethanol", sf.IGNORE) ], after)
        self.assertIn("Warning: the weight 'many' of ethanol", output)
        self.assertIn("1 compounds are ignored", output)

if __name__ == "__main__":
    unittest.main()

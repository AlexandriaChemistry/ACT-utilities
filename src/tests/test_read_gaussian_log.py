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
Tests of read_gaussian_log, that the quadrupole of a Gaussian log file is
stored in the definition of Buckingham that ACT uses, see
gaussian_to_buckingham. They are skipped if the modules that
read_gaussian_log needs cannot be imported.
"""

import os, sys, unittest

testDir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(testDir))

try:
    import read_gaussian_log
    from molprops import Experiment
    available = True
except ImportError:
    available = False

# From the log file of 1-butanol at the B3LYP/aug-cc-pVTZ level of theory
butanol = [ " Quadrupole moment (field-independent basis, Debye-Ang):\n",
            "   XX=            -31.3767   YY=            -34.8332   ZZ=            -33.5904\n",
            "   XY=              4.0125   XZ=              0.0052   YZ=              0.0002\n",
            " Traceless Quadrupole moment (field-independent basis, Debye-Ang):\n",
            "   XX=              1.8901   YY=             -1.5664   ZZ=             -0.3237\n",
            "   XY=              4.0125   XZ=              0.0052   YZ=              0.0002\n",
            " Octapole moment (field-independent basis, Debye-Ang**2):\n" ]

@unittest.skipUnless(available, "read_gaussian_log cannot be imported")
class ReadGaussianLogTest(unittest.TestCase):

    def test_factor(self):
        self.assertEqual("2.83515", read_gaussian_log.gaussian_to_buckingham("1.8901"))
        self.assertEqual("-2.34960", read_gaussian_log.gaussian_to_buckingham("-1.5664"))
        self.assertEqual("0.00000", read_gaussian_log.gaussian_to_buckingham("0.0000"))

    def test_quadrupole(self):
        """The quadrupole in the molprop is 1/2 sum q (3 r r - r^2 I)"""
        gr = read_gaussian_log.GaussianReader("1-butanol", None, {}, False, 0)
        gr.tcmap["Temp"] = 0
        gr.exper = Experiment("Theory", "Spoel2022a", "Gaussian", "B3LYP", "aug-cc-pVTZ",
                              "minimum", "Opt", "butanol.log", useForces=False)
        self.assertEqual(3, gr.get_quadrupole(butanol, 3))
        self.assertEqual(1, len(gr.exper.quadrupole))
        quad = gr.exper.quadrupole[0]
        self.assertEqual("B", quad["unit"])
        # From the tensor that is not traceless, the first three lines:
        # Theta = 3/2 (Q - Tr(Q)/3)
        words = (butanol[1] + butanol[2]).split()
        Q     = { words[i].strip("=").lower(): float(words[i+1]) for i in range(0, 12, 2) }
        trace = Q["xx"] + Q["yy"] + Q["zz"]
        for comp in [ "xx", "yy", "zz" ]:
            self.assertAlmostEqual(1.5*(Q[comp] - trace/3), float(quad[comp]), delta=2e-4)
        for comp in [ "xy", "xz", "yz" ]:
            self.assertAlmostEqual(1.5*Q[comp], float(quad[comp]), delta=1e-6)
        # Traceless within the four decimals of the log file
        self.assertAlmostEqual(0, sum([ float(quad[comp]) for comp in [ "xx", "yy", "zz" ] ]), delta=2e-4)
        # Reading the section again replaces the quadrupole
        gr.get_quadrupole(butanol, 3)
        self.assertEqual(1, len(gr.exper.quadrupole))

if __name__ == "__main__":
    unittest.main()

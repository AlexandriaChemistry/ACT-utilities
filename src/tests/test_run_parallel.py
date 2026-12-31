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
Tests of run_parallel.py, which runs the tests that unittest discovers in
several processes, see https://github.com/AlexandriaChemistry/ACT/issues/1820:
it must report what unittest reports, and fail when unittest fails.
"""

import os, shutil, subprocess, sys, tempfile, unittest

testDir = os.path.dirname(os.path.abspath(__file__))
runner  = os.path.join(testDir, "run_parallel.py")

# Test files for the runner. Their names do not match the pattern of the
# tests of ACT-utilities.
passing = '''
import os, unittest

class First(unittest.TestCase):
    def test_one(self):
        print("printed by a test that passes")
    def test_two(self):
        self.assertEqual(2, 1 + 1)

class WithClassFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A line for each time that the class is set up
        with open(os.environ["FIXTURE_LOG"], "a") as log:
            log.write("%d\\n" % os.getpid())
        cls.value = 3
    def test_a(self):
        self.assertEqual(3, self.value)
    def test_b(self):
        self.assertEqual(3, self.value)
    def test_c(self):
        self.assertEqual(3, self.value)

class Skips(unittest.TestCase):
    @unittest.skip("not today")
    def test_skipped(self):
        pass
    @unittest.expectedFailure
    def test_expected_failure(self):
        self.assertEqual(1, 2)
'''

failing = '''
import unittest

class Fails(unittest.TestCase):
    def test_fails(self):
        print("printed by the test that fails")
        self.assertEqual(1, 2)
    def test_raises(self):
        raise RuntimeError("raised by a test")
    def test_subtests(self):
        for i in range(3):
            with self.subTest(i=i):
                self.assertNotEqual(1, i)
    def test_passes(self):
        pass
'''

crashing = '''
import os, unittest

class Crashes(unittest.TestCase):
    def test_process_ends(self):
        os._exit(3)
'''

notLoading = '''
import a_module_that_does_not_exist
'''

def testName(owner, method):
    """The name that unittest gives a test of a class: the runner prints
    what unittest prints, and that has the method once more from Python 3.11."""
    if sys.version_info >= ( 3, 11 ):
        return "%s (%s.%s)" % ( method, owner, method )
    return "%s (%s)" % ( method, owner )

class RunParallelTest(unittest.TestCase):
    def setUp(self):
        self.workDir = tempfile.mkdtemp()
        self.log     = os.path.join(self.workDir, "fixture.log")

    def tearDown(self):
        shutil.rmtree(self.workDir, ignore_errors=True)

    def write(self, name, text):
        with open(os.path.join(self.workDir, name), "w") as outf:
            outf.write(text)

    def run_tests(self, *args):
        env = dict(os.environ, FIXTURE_LOG=self.log)
        return subprocess.run([ sys.executable, runner, "-s", self.workDir, "-p", "sample_*.py" ] + list(args),
                              env=env, capture_output=True, text=True, timeout=300)

    def test_all_pass(self):
        """Tests that pass give status 0, and the summary of unittest."""
        self.write("sample_passing.py", passing)
        result = self.run_tests("-j", "3", "-v")
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("Ran 7 tests in ", result.stderr)
        self.assertIn("with 3 processes", result.stderr)
        self.assertIn("OK (skipped=1, expected failures=1)", result.stderr)
        self.assertIn(testName("sample_passing.First", "test_one") + " ... ok", result.stderr)
        self.assertIn(testName("sample_passing.Skips", "test_skipped") + " ... skipped 'not today'", result.stderr)
        # What a test that passes prints is not shown
        self.assertNotIn("printed by a test that passes", result.stdout + result.stderr)

    def test_class_fixture_once(self):
        """The tests of a class with a setUpClass run in one process, after one set-up."""
        self.write("sample_passing.py", passing)
        result = self.run_tests("-j", "4")
        self.assertEqual(0, result.returncode, result.stderr)
        with open(self.log) as inf:
            self.assertEqual(1, len(inf.readlines()))

    def test_one_process(self):
        """One process gives the same result."""
        self.write("sample_passing.py", passing)
        result = self.run_tests("-j", "1")
        self.assertEqual(0, result.returncode, result.stderr)
        self.assertIn("with 1 process ", result.stderr)
        self.assertIn("OK (skipped=1, expected failures=1)", result.stderr)

    def test_failures(self):
        """A failure, an error and a failed subtest give status 1 and are reported."""
        self.write("sample_passing.py", passing)
        self.write("sample_failing.py", failing)
        result = self.run_tests("-j", "2", "-v", "--durations", "2")
        self.assertEqual(1, result.returncode, result.stderr)
        self.assertIn("Ran 11 tests in ", result.stderr)
        self.assertIn("FAILED (failures=2, errors=1, skipped=1, expected failures=1)", result.stderr)
        self.assertIn("FAIL: " + testName("sample_failing.Fails", "test_fails"), result.stderr)
        self.assertIn("ERROR: " + testName("sample_failing.Fails", "test_raises"), result.stderr)
        self.assertIn("RuntimeError: raised by a test", result.stderr)
        self.assertIn("FAIL: " + testName("sample_failing.Fails", "test_subtests") + " (i=1)", result.stderr)
        self.assertIn(testName("sample_failing.Fails", "test_fails") + " ... FAIL", result.stderr)
        self.assertIn(testName("sample_failing.Fails", "test_passes") + " ... ok", result.stderr)
        # What the test that fails printed comes with its failure
        self.assertIn("printed by the test that fails", result.stderr)
        self.assertIn("Slowest test durations", result.stderr)

    def test_module_that_does_not_load(self):
        """A test file that cannot be imported is an error, as with unittest."""
        self.write("sample_passing.py", passing)
        self.write("sample_broken.py", notLoading)
        result = self.run_tests("-j", "2")
        self.assertEqual(1, result.returncode, result.stderr)
        self.assertIn("a_module_that_does_not_exist", result.stderr)
        self.assertIn("errors=1", result.stderr)

    def test_process_that_ends(self):
        """A process that ends without an answer is an error, not a hang."""
        self.write("sample_crashing.py", crashing)
        result = self.run_tests("-j", "2")
        self.assertEqual(1, result.returncode, result.stderr)
        self.assertIn("ended without a result", result.stderr)
        self.assertIn("FAILED (errors=", result.stderr)

    def test_no_tests(self):
        """No tests at all is status 5, as with unittest."""
        result = self.run_tests("-j", "2")
        self.assertEqual(5, result.returncode, result.stderr)
        self.assertIn("NO TESTS RAN", result.stderr)

if __name__ == "__main__":
    unittest.main()

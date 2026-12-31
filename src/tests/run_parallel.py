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
Runs the tests that "python -m unittest discover" finds, in several
processes at once:

    python run_parallel.py -v -p "test_*openmm*.py"

The tests of the OpenMM interface spend most of their time in runs of the
alexandria program and in OpenMM on one core, see
https://github.com/AlexandriaChemistry/ACT/issues/1820, and each test works
in a directory of its own, so they can run side by side.

Each test is a task for a process, such that the processes stay busy until
the last test. The tests of a class with a setUpClass or tearDownClass, or
of a module with a setUpModule or tearDownModule, are one task: what these
make is made once, as without this script. What a test prints is shown only
if it fails. The exit status is 0 if all tests pass, 1 if not, and 5 if
there are no tests, as that of unittest.
"""

import argparse, concurrent.futures, multiprocessing, os, sys, time, unittest
from concurrent.futures.process import BrokenProcessPool

def flatten(suite):
    """The tests of a suite and of the suites in it, in order."""
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item

def ownFixture(owner, names):
    """Whether a class or module has one of the fixtures of unittest."""
    for name in names:
        fixture = getattr(owner, name, None)
        if fixture is None:
            continue
        if isinstance(owner, type):
            # That of unittest.TestCase itself does nothing
            if getattr(fixture, "__func__", fixture) is getattr(getattr(unittest.TestCase, name), "__func__", None):
                continue
        return True
    return False

def taskKey(test):
    """What the tests that must run in one process have in common."""
    cls    = type(test)
    module = sys.modules.get(cls.__module__)
    if module is not None and ownFixture(module, [ "setUpModule", "tearDownModule" ]):
        return cls.__module__
    if ownFixture(cls, [ "setUpClass", "tearDownClass" ]):
        return "%s.%s" % ( cls.__module__, cls.__qualname__ )
    return test.id()

def findTasks(startDir, pattern, topDir):
    """Returns the tasks, each a list of the names of its tests, and the
    tests that unittest made for what it could not load."""
    suite  = unittest.defaultTestLoader.discover(startDir, pattern=pattern, top_level_dir=topDir)
    tasks  = {}
    failed = []
    for test in flatten(suite):
        if type(test).__name__ in [ "_FailedTest", "ModuleSkipped" ]:
            failed.append(test)
        else:
            tasks.setdefault(taskKey(test), []).append(test.id())
    return list(tasks.values()), failed

class Recorder(unittest.TestResult):
    """Keeps the outcome and the time of each test."""
    def __init__(self):
        super().__init__()
        # What a test prints is kept, and shown with its failure only
        self.buffer  = True
        self.records = []

    def counts(self):
        return [ len(self.failures), len(self.errors), len(self.skipped),
                 len(self.expectedFailures), len(self.unexpectedSuccesses) ]

    def startTest(self, test):
        super().startTest(test)
        self.before = self.counts()
        self.start  = time.perf_counter()

    def stopTest(self, test):
        seconds = time.perf_counter() - self.start
        status  = "ok"
        for name, before, after in zip([ "FAIL", "ERROR", "skipped", "expected failure", "unexpected success" ],
                                       self.before, self.counts()):
            if after > before:
                status = name
                break
        self.records.append(( str(test), status, seconds ))
        super().stopTest(test)

    def outcome(self):
        """What the process that started the task gets back."""
        return { "records":    self.records,
                 "failures":   [ ( str(test), text ) for test, text in self.failures ],
                 "errors":     [ ( str(test), text ) for test, text in self.errors ],
                 "skipped":    [ ( str(test), text ) for test, text in self.skipped ],
                 "unexpected": [ str(test) for test in self.unexpectedSuccesses ] }

def startWorker(path):
    """A new process has the Python path of the process that found the tests."""
    sys.path[:] = path

def runTask(names):
    """Runs the tests with these names, in the process of the caller."""
    suite  = unittest.TestSuite(flatten(unittest.defaultTestLoader.loadTestsFromNames(names)))
    result = Recorder()
    suite.run(result)
    return result.outcome()

def runFailed(tests):
    """The outcome of the tests that unittest made for what it could not load."""
    result = Recorder()
    unittest.TestSuite(tests).run(result)
    return result.outcome()

def report(outcomes, seconds, jobs, verbose, durations, out):
    """Prints the failures and the summary as unittest does, and returns the exit status."""
    records  = [ r for o in outcomes for r in o["records"] ]
    failures = [ f for o in outcomes for f in o["failures"] ]
    errors   = [ e for o in outcomes for e in o["errors"] ]
    skipped  = [ s for o in outcomes for s in o["skipped"] ]
    surprise = [ u for o in outcomes for u in o["unexpected"] ]
    expected = sum(1 for r in records if r[1] == "expected failure")
    if not verbose:
        out.write("\n")
    for kind, items in [ ( "ERROR", errors ), ( "FAIL", failures ) ]:
        for name, text in items:
            out.write("%s\n%s: %s\n%s\n%s\n" % ( "="*70, kind, name, "-"*70, text ))
    for name in surprise:
        out.write("%s\nUNEXPECTED SUCCESS: %s\n" % ( "="*70, name ))
    if durations > 0:
        out.write("Slowest test durations\n%s\n" % ( "-"*70 ))
        for name, _, sec in sorted(records, key=lambda r: -r[2])[:durations]:
            out.write("%-10s %s\n" % ( "%.3fs" % sec, name ))
        out.write("\n")
    out.write("%s\nRan %d test%s in %.3fs, with %d process%s (the tests took %.3fs together)\n\n" %
              ( "-"*70, len(records), "" if len(records) == 1 else "s", seconds,
                jobs, "" if jobs == 1 else "es", sum(r[2] for r in records) ))
    details = []
    for label, number in [ ( "failures", len(failures) ), ( "errors", len(errors) ),
                           ( "skipped", len(skipped) ), ( "expected failures", expected ),
                           ( "unexpected successes", len(surprise) ) ]:
        if number > 0:
            details.append("%s=%d" % ( label, number ))
    details = " (%s)" % ", ".join(details) if details else ""
    if failures or errors or surprise:
        out.write("FAILED%s\n" % details)
        return 1
    if not records:
        out.write("NO TESTS RAN%s\n" % details)
        return 5
    out.write("OK%s\n" % details)
    return 0

def show(outcome, verbose, out):
    """Prints the tests of a task that is done."""
    reasons = dict(outcome["skipped"])
    for name, status, seconds in outcome["records"]:
        if verbose:
            if status == "skipped":
                status = "skipped %r" % reasons.get(name, "")
            out.write("%s ... %s (%.1f s)\n" % ( name, status, seconds ))
        else:
            out.write({ "ok": ".", "FAIL": "F", "ERROR": "E", "skipped": "s",
                        "expected failure": "x", "unexpected success": "u" }[status])
    out.flush()

def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the tests that unittest discovers in several processes at once.")
    parser.add_argument("-s", "--start-directory", default=".", help="Directory to look for the tests in (default: the current one)")
    parser.add_argument("-p", "--pattern", default="test*.py", help="Pattern of the names of the test files (default: test*.py)")
    parser.add_argument("-t", "--top-level-directory", default=None, help="Top level directory of the project (default: the start directory)")
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1, help="Number of processes (default: the number of cores, %d here)" % ( os.cpu_count() or 1 ))
    parser.add_argument("-v", "--verbose", action="store_true", help="Print a line for each test, with its time")
    parser.add_argument("--durations", type=int, default=0, metavar="N", help="Print the N slowest tests")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        parser.error("The number of processes must be at least 1")

    out   = sys.stderr
    start = time.perf_counter()
    tasks, failed = findTasks(args.start_directory, args.pattern, args.top_level_directory)
    jobs     = max(1, min(args.jobs, len(tasks)))
    outcomes = []
    if failed:
        outcomes.append(runFailed(failed))
        show(outcomes[-1], args.verbose, out)
    broken = None
    if tasks:
        # New processes that share nothing with this one, on all systems
        context = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=jobs, mp_context=context,
                                                    initializer=startWorker, initargs=( list(sys.path), )) as pool:
            futures = { pool.submit(runTask, names): names for names in tasks }
            for future in concurrent.futures.as_completed(futures):
                try:
                    outcomes.append(future.result())
                except BrokenProcessPool as error:
                    # A process ended without an answer, for instance in a crash
                    # of a library: this test may be the one, or one that ran at
                    # the same time
                    broken = error
                    outcomes.append({ "records": [], "failures": [], "skipped": [], "unexpected": [],
                                      "errors": [ ( ", ".join(futures[future]),
                                                    "The process that ran this ended without a result: %s\n" % error ) ] })
                    continue
                show(outcomes[-1], args.verbose, out)
    return report(outcomes, time.perf_counter() - start, jobs, args.verbose, args.durations, out)

if __name__ == "__main__":
    sys.exit(main())

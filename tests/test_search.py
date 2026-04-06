import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock
import time
import os

from agent_loop import cli


class SearchCLITests(unittest.TestCase):
    def test_search_accepts_within(self) -> None:
        # Create a dummy file
        dummy_file = Path("dummy_file.txt")
        dummy_file.touch()

        try:
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                exit_code = cli.main(
                    ["search", "--within", "1d"]
                )

            self.assertEqual(exit_code, 0)
            self.assertIn(str(dummy_file), stdout.getvalue())
            self.assertEqual(stderr.getvalue(), "")

        finally:
            dummy_file.unlink()

    def test_search_with_old_file(self) -> None:
        # Create a dummy file and set its modification time to be in the past
        dummy_file = Path("dummy_file_old.txt")
        dummy_file.touch()
        two_days_ago = time.time() - 2 * 24 * 60 * 60
        os.utime(dummy_file, (two_days_ago, two_days_ago))

        try:
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                exit_code = cli.main(
                    ["search", "--within", "1d"]
                )

            self.assertEqual(exit_code, 0)
            self.assertNotIn(str(dummy_file), stdout.getvalue())
            self.assertEqual(stderr.getvalue(), "")

        finally:
            dummy_file.unlink()

    def test_search_invalid_within(self) -> None:
        stderr = io.StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as cm:
            cli.main(
                ["search", "--within", "foo"]
            )
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("Invalid timespan", stderr.getvalue())

if __name__ == "__main__":
    unittest.main()


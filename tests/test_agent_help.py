import io
import unittest
from contextlib import redirect_stdout

from agent_loop import agent_help


class AgentHelpTests(unittest.TestCase):
    def test_agent_help_prints_loop_help(self) -> None:
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            exit_code = agent_help.main([])

        self.assertEqual(exit_code, 0)
        self.assertIn("agent-loop", stdout.getvalue())
        self.assertIn("agent-loop guide for Codex", stdout.getvalue())


import os
import tempfile
import unittest

from src.analytics import _monthly_path, log_question


class TestLogPermissions(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "POSIX file permissions")
    def test_logs_are_owner_only(self):
        with tempfile.TemporaryDirectory() as d:
            questions = os.path.join(d, "questions.log")
            unanswered = os.path.join(d, "unanswered.log")
            log_question(
                questions_log=questions,
                unanswered_log=unanswered,
                question="secret?",
                mode="fallback",
                delivered=True,
                best_source=None,
            )
            for base in (questions, unanswered):
                self.assertEqual(os.stat(_monthly_path(base)).st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()

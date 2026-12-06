"""Button layouts and callback parsing (stdlib only)."""
import unittest

from src.buttons import (
    MAX_LABEL,
    PAGE_SIZE,
    admin_menu,
    group_mode_buttons,
    answer_buttons,
    back_rows,
    clamp_page,
    feedback_buttons,
    label,
    main_menu,
    page_count,
    page_of,
    parse_callback,
    question_page,
)


def data(rows):
    return [d for row in rows for _, d in row]


class TestButtons(unittest.TestCase):
    def test_menu_hides_admin_button_from_normal_users(self):
        self.assertEqual(data(main_menu()), ["menu:questions", "menu:help"])

    def test_menu_shows_admin_button_to_admins(self):
        self.assertIn("menu:admin", data(main_menu(admin=True)))

    def test_menu_omits_questions_when_docs_have_no_headings(self):
        self.assertNotIn("menu:questions", data(main_menu(has_questions=False)))

    def test_admin_submenu_has_the_admin_actions_and_a_way_back(self):
        d = data(admin_menu())
        for want in ("admin:reload", "admin:stats", "admin:docs", "admin:upload", "admin:groupmode", "admin:log", "menu:home"):
            self.assertIn(want, d)

    def test_group_mode_picker_ticks_the_current_mode(self):
        rows = group_mode_buttons("questions")
        labels = [r[0][0] for r in rows]
        self.assertTrue(labels[1].startswith("✅"))
        self.assertFalse(labels[0].startswith("✅"))
        self.assertEqual(data(rows), ["admin:gm:mention", "admin:gm:questions", "admin:gm:all", "admin:gm:reset", "menu:admin"])

    def test_page_math(self):
        self.assertEqual(page_count(0), 1)
        self.assertEqual(page_count(PAGE_SIZE), 1)
        self.assertEqual(page_count(PAGE_SIZE + 1), 2)
        self.assertEqual(clamp_page(99, 14), 2)
        self.assertEqual(clamp_page(-3, 14), 0)
        self.assertEqual(page_of(0), 0)
        self.assertEqual(page_of(PAGE_SIZE), 1)

    def test_question_page_uses_global_indexes_and_short_labels(self):
        questions = [f"Q{i} " + "very long " * 20 for i in range(14)]
        first = question_page(questions, 0)
        self.assertEqual(data(first)[:PAGE_SIZE], [f"q:{i}" for i in range(PAGE_SIZE)])
        self.assertIn("menu:qp:1", data(first))
        self.assertNotIn("menu:qp:-1", data(first))
        last = question_page(questions, 2)
        self.assertEqual(data(last)[:2], ["q:12", "q:13"])
        self.assertIn("menu:qp:1", data(last))
        self.assertNotIn("menu:qp:3", data(last))
        self.assertEqual(data(last)[-1], "menu:home")
        for rows in (first, last):
            for row in rows:
                for text, cb in row:
                    self.assertLessEqual(len(cb.encode()), 64)
                    self.assertLessEqual(len(text), MAX_LABEL + 10)

    def test_single_page_has_no_navigation_row(self):
        d = data(question_page(["a", "b", "c"]))
        self.assertEqual(d, ["q:0", "q:1", "q:2", "menu:home"])

    def test_stale_page_number_is_clamped(self):
        self.assertEqual(data(question_page(["a", "b"], 50)), ["q:0", "q:1", "menu:home"])

    def test_label_collapses_whitespace_and_truncates(self):
        self.assertEqual(label("  a \n b  "), "a b")
        self.assertTrue(label("x" * 100).endswith("…"))

    def test_feedback_buttons(self):
        self.assertEqual(data(feedback_buttons()), ["fb:up", "fb:down"])

    def test_answer_buttons_go_back_to_the_questions_page(self):
        self.assertEqual(data(answer_buttons(2)), ["fb:up", "fb:down", "menu:qp:2", "menu:home"])
        self.assertEqual(data(answer_buttons(1, feedback=False)), ["menu:qp:1", "menu:home"])

    def test_back_rows(self):
        self.assertEqual(data(back_rows()), ["menu:home"])
        self.assertEqual(data(back_rows("menu:admin")), ["menu:admin"])

    def test_parse_callback_accepts_known_and_rejects_junk(self):
        self.assertEqual(parse_callback("q:3"), {"type": "question", "index": 3})
        self.assertEqual(parse_callback("fb:down"), {"type": "feedback", "vote": "down"})
        self.assertEqual(parse_callback("admin:reload"), {"type": "admin", "action": "reload"})
        self.assertEqual(parse_callback("admin:docs"), {"type": "admin", "action": "docs"})
        self.assertEqual(parse_callback("admin:groupmode"), {"type": "admin", "action": "groupmode"})
        self.assertEqual(parse_callback("admin:gm:all"), {"type": "admin", "action": "gm", "mode": "all"})
        self.assertEqual(parse_callback("admin:gm:reset"), {"type": "admin", "action": "gm", "mode": "reset"})
        self.assertEqual(parse_callback("menu:home"), {"type": "menu", "action": "home"})
        self.assertEqual(parse_callback("menu:admin"), {"type": "menu", "action": "admin"})
        self.assertEqual(parse_callback("menu:noop"), {"type": "menu", "action": "noop"})
        self.assertEqual(parse_callback("menu:qp:2"), {"type": "menu", "action": "page", "page": 2})
        for bad in (None, 5, "", "q:", "q:abc", "q:1234", "fb:maybe", "admin:drop", "admin:home", "admin:gm:bogus",
                    "menu:x", "menu:reload", "menu:qp:", "menu:qp:-1", "q:1" * 40):
            self.assertIsNone(parse_callback(bad), repr(bad))


if __name__ == "__main__":
    unittest.main()

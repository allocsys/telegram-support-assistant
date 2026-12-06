import unittest

from src.webhook import bot_mode, webhook_settings

TOKEN = "123:ABC"


class BotModeTests(unittest.TestCase):
    def test_default_is_polling(self):
        self.assertEqual(bot_mode({}), "polling")
        self.assertEqual(bot_mode({"BOT_MODE": "  "}), "polling")

    def test_webhook_and_case(self):
        self.assertEqual(bot_mode({"BOT_MODE": "Webhook"}), "webhook")

    def test_unknown_mode_is_an_error(self):
        with self.assertRaises(ValueError):
            bot_mode({"BOT_MODE": "websocket"})


class WebhookSettingsTests(unittest.TestCase):
    def test_needs_a_public_url(self):
        with self.assertRaises(ValueError):
            webhook_settings({}, TOKEN)

    def test_https_only(self):
        with self.assertRaises(ValueError):
            webhook_settings({"WEBHOOK_URL": "http://example.com"}, TOKEN)

    def test_render_url_and_port(self):
        s = webhook_settings({"RENDER_EXTERNAL_URL": "https://bot.onrender.com/", "PORT": "8080"}, TOKEN)
        self.assertEqual(s.port, 8080)
        self.assertTrue(s.webhook_url.startswith("https://bot.onrender.com/"))
        self.assertTrue(s.webhook_url.endswith(s.url_path))
        self.assertEqual(s.listen, "0.0.0.0")

    def test_default_port(self):
        s = webhook_settings({"WEBHOOK_URL": "https://x.example"}, TOKEN)
        self.assertEqual(s.port, 10000)

    def test_bad_port(self):
        for bad in ("abc", "0", "70000"):
            with self.assertRaises(ValueError):
                webhook_settings({"WEBHOOK_URL": "https://x.example", "PORT": bad}, TOKEN)

    def test_path_and_secret_are_derived_and_hide_the_token(self):
        s = webhook_settings({"WEBHOOK_URL": "https://x.example"}, TOKEN)
        self.assertNotIn(TOKEN, s.webhook_url)
        self.assertNotIn(TOKEN, s.secret_token)
        self.assertRegex(s.secret_token, r"^[A-Za-z0-9_-]{1,256}$")
        again = webhook_settings({"WEBHOOK_URL": "https://x.example"}, TOKEN)
        self.assertEqual(s, again)
        other = webhook_settings({"WEBHOOK_URL": "https://x.example"}, "999:ZZZ")
        self.assertNotEqual(s.url_path, other.url_path)
        self.assertNotEqual(s.secret_token, other.secret_token)

    def test_overrides(self):
        s = webhook_settings(
            {"WEBHOOK_URL": "https://x.example", "WEBHOOK_PATH": "/hook/", "WEBHOOK_SECRET": "abc_DEF-1"}, TOKEN
        )
        self.assertEqual(s.url_path, "hook")
        self.assertEqual(s.webhook_url, "https://x.example/hook")
        self.assertEqual(s.secret_token, "abc_DEF-1")

    def test_bad_secret(self):
        with self.assertRaises(ValueError):
            webhook_settings({"WEBHOOK_URL": "https://x.example", "WEBHOOK_SECRET": "no spaces!"}, TOKEN)

    def test_drop_pending_is_off_by_default(self):
        self.assertFalse(webhook_settings({"WEBHOOK_URL": "https://x.example"}, TOKEN).drop_pending)
        self.assertTrue(
            webhook_settings({"WEBHOOK_URL": "https://x.example", "WEBHOOK_DROP_PENDING": "true"}, TOKEN).drop_pending
        )


if __name__ == "__main__":
    unittest.main()

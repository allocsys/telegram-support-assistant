"""Order number detection and the order adapters (stdlib only)."""
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from src.config import load_config
from src.orders import (
    FileAdapter,
    OrderLookupError,
    RestAdapter,
    build_adapter,
    find_order_number,
    format_order,
    mask_order_number,
    to_info,
)


class TestFind(unittest.TestCase):
    def test_numbers_with_a_hint_are_found(self):
        cases = {
            "where is order ORD-1001?": "ORD-1001",
            "ORD-1002 status please": "ORD-1002",
            "order #4821": "4821",
            "Order number: a12345": "A12345",
            "my parcel 99812 has not come": "99812",
            "track #7777": "7777",
            "order no. 5550": "5550",
        }
        for text, want in cases.items():
            self.assertEqual(find_order_number(text), want, text)

    def test_ordinary_numbers_are_not_orders(self):
        for text in ("I have 3 orders", "call me on 5551234", "we open at 9am", "ordered 5555 yesterday", "", "orders 1234"):
            self.assertIsNone(find_order_number(text), text)

    def test_masking_hides_the_number(self):
        self.assertEqual(mask_order_number("where is order ord-1001?", "ORD-1001"), "where is order <order>?")
        self.assertEqual(mask_order_number("hello", None), "hello")


class TestInfo(unittest.TestCase):
    def test_only_safe_fields_are_kept(self):
        info = to_info(
            "A1",
            {"Status": "Shipped", "customer_name": "Ann", "address": "1 Main St", "tracking_number": "T9", "eta": "2026-12-09"},
        )
        self.assertEqual(info.status, "Shipped")
        self.assertEqual(info.fields, {"eta": "2026-12-09", "tracking": "T9"})
        text = format_order(info)
        self.assertIn("Order A1: Shipped", text)
        self.assertNotIn("Ann", text)
        self.assertNotIn("Main St", text)

    def test_no_status_means_no_info(self):
        self.assertIsNone(to_info("A1", {"eta": "soon"}))
        self.assertIsNone(to_info("A1", ["x"]))
        self.assertEqual(to_info("A1", "Packed").status, "Packed")


class TestFileAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, text):
        path = os.path.join(self.dir, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def test_json_lookup_ignores_case_and_hash(self):
        path = self.write("o.json", json.dumps({"ORD-1": {"status": "Shipped"}}))
        adapter = build_adapter(path)
        self.assertEqual(adapter.lookup("ord-1").status, "Shipped")
        self.assertEqual(adapter.lookup("#ORD-1").status, "Shipped")
        self.assertIsNone(adapter.lookup("ORD-2"))

    def test_json_list_form_and_csv(self):
        path = self.write("o.json", json.dumps([{"order_id": "77", "status": "Packed"}]))
        self.assertEqual(FileAdapter(path).lookup("77").status, "Packed")
        csv_path = self.write("o.csv", "order_id,status,eta\nA9,Shipped,2026-12-10\n")
        info = FileAdapter(csv_path).lookup("a9")
        self.assertEqual((info.status, info.fields["eta"]), ("Shipped", "2026-12-10"))

    def test_file_changes_are_picked_up(self):
        path = self.write("o.json", json.dumps({"1": {"status": "Packed"}}))
        adapter = FileAdapter(path)
        self.assertEqual(adapter.lookup("1").status, "Packed")
        self.write("o.json", json.dumps({"1": {"status": "Shipped today"}}))
        self.assertEqual(adapter.lookup("1").status, "Shipped today")

    def test_broken_or_missing_file_raises_lookup_error(self):
        with self.assertRaises(OrderLookupError):
            FileAdapter(os.path.join(self.dir, "missing.json")).lookup("1")
        with self.assertRaises(OrderLookupError):
            FileAdapter(self.write("bad.json", "{not json")).lookup("1")


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        _Handler.seen.append((self.path, self.headers.get("Authorization")))
        if self.path.endswith("/ORD-1"):
            body = json.dumps({"order": {"status": "Shipped", "email": "x@y.z", "tracking_url": "https://t/1"}}).encode()
            self.send_response(200)
        elif self.path.endswith("/BAD"):
            body = b"<html>oops</html>"
            self.send_response(200)
        elif self.path.endswith("/BOOM"):
            body = b"{}"
            self.send_response(500)
        else:
            body = b"{}"
            self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


class TestRestAdapter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), _Handler)
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/orders/{{id}}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        _Handler.seen = []

    def test_found_order_with_token_and_wrapper(self):
        adapter = RestAdapter(self.url, token="secret", timeout=2)
        info = adapter.lookup("ord-1")
        self.assertEqual(info.status, "Shipped")
        self.assertEqual(info.fields, {"tracking": "https://t/1"})  # the e-mail is never read
        self.assertEqual(_Handler.seen, [("/orders/ORD-1", "Bearer secret")])

    def test_unknown_order_is_none_and_errors_raise(self):
        adapter = RestAdapter(self.url, timeout=2)
        self.assertIsNone(adapter.lookup("NOPE"))
        with self.assertRaisesRegex(OrderLookupError, "HTTP 500"):
            adapter.lookup("BOOM")
        with self.assertRaisesRegex(OrderLookupError, "JSON"):
            adapter.lookup("BAD")

    def test_unreachable_server_raises(self):
        with self.assertRaises(OrderLookupError):
            RestAdapter("http://127.0.0.1:9/orders/{id}", timeout=1).lookup("1")

    def test_the_id_is_url_encoded(self):
        RestAdapter(self.url, timeout=2).lookup("a/b?c")
        self.assertEqual(_Handler.seen[0][0], "/orders/A%2FB%3FC")


class TestConfig(unittest.TestCase):
    def test_source_validation(self):
        self.assertEqual(load_config({"BOT_TOKEN": "t"}).order_source, "")
        self.assertEqual(load_config({"BOT_TOKEN": "t", "ORDER_SOURCE": "demo/orders.json"}).order_source, "demo/orders.json")
        for bad in ("orders.txt", "ftp://x/{id}", "https://shop.example/api/orders"):
            with self.assertRaises(ValueError, msg=bad):
                load_config({"BOT_TOKEN": "t", "ORDER_SOURCE": bad})
        with self.assertRaisesRegex(ValueError, "ORDER_TIMEOUT"):
            load_config({"BOT_TOKEN": "t", "ORDER_TIMEOUT": "60"})
        with self.assertRaisesRegex(ValueError, "ORDER_DAILY_LIMIT"):
            load_config({"BOT_TOKEN": "t", "ORDER_DAILY_LIMIT": "0"})


if __name__ == "__main__":
    unittest.main()

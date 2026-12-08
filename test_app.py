# Local checks of the contract with the app: find_files' ranking (the same cases as the app's RankTest.kt),
# the tools added on 2026-12-08 on the fake phone, and their calls through the grammar's regex twin.
# Run with uv run python -m unittest.

import json
import re
import unittest
from datetime import datetime

import eval
from app import grammar, sim
from app.files import edits, rank

NAMES = ["march-invoice.pdf", "2026-march-invoice-final.pdf", "invoice.pdf", "2026-march-invoce.pdf", "February_Invoice.txt",
         "Tax return 2025.pdf", "tax-receipts.md", "fax-cover.docx", "notes.md", "Meeting notes 2026-03-12.txt", "Lucía CV.pdf",
         "lucia-cover-letter.md", "IMG_20260312_101500.jpg", "passport-scan.pdf", "Passport renewal checklist.txt",
         "recipe-lasagna.md", "todo.md", "budget_2026.xlsx", "Budget 2025 FINAL v2.xlsx", "contract_apartment_signed.pdf", "README.md"]
FILES = [{"name": name, "folder": "Documents/", "text": "Total: 412.50 EUR"} for name in NAMES]


# The matching file names, best first.
def top(query):
    return [file["name"] for file, _ in rank(query, FILES)]


# A tool call as the model writes it; lists and booleans as JSON.
def call(tool, /, **args):
    params = "".join(f"<parameter={key}>\n{json.dumps(value) if isinstance(value, (list, bool)) else value}\n</parameter>\n"
                     for key, value in args.items())
    return f"<tool_call>\n<function={tool}>\n{params}</function>\n</tool_call>"


# A phone on Wednesday 2026-11-18 at 10:00 in Rome.
def phone(**state):
    return sim.Phone(state, datetime(2026, 11, 18, 10, 0))


class RankTests(unittest.TestCase):
    def test_exact_name_first(self):
        for query, name in [("march invoice", "march-invoice.pdf"), ("march-invoice.pdf", "march-invoice.pdf"), ("invoice", "invoice.pdf"),
                            ("notes", "notes.md"), ("readme", "README.md"), ("TODO", "todo.md"), ("cv", "Lucía CV.pdf")]:
            self.assertEqual(top(query)[0], name, query)

    def test_longer_run_before_shorter(self):
        self.assertEqual(top("march invoice")[:2], ["march-invoice.pdf", "2026-march-invoice-final.pdf"])
        for query, name in [("meeting notes", "Meeting notes 2026-03-12.txt"), ("tax return", "Tax return 2025.pdf"),
                            ("lasagna recipe", "recipe-lasagna.md"), ("apartment contract", "contract_apartment_signed.pdf")]:
            self.assertEqual(top(query)[0], name, query)

    def test_shorter_name_wins_a_tie(self):
        self.assertEqual(top("passport")[0], "passport-scan.pdf")
        self.assertEqual(top("lucia")[0], "Lucía CV.pdf")

    def test_separators_case_and_accents(self):
        for query, name in [("LUCIA cv", "Lucía CV.pdf"), ("lucía", "Lucía CV.pdf"), ("img 20260312", "IMG_20260312_101500.jpg"),
                            ("budget 2026", "budget_2026.xlsx")]:
            self.assertEqual(top(query)[0], name, query)

    def test_words_as_typed_beat_a_typo(self):
        self.assertEqual(top("2025 budget")[0], "Budget 2025 FINAL v2.xlsx")
        self.assertEqual(top("marhc invoice")[0], "march-invoice.pdf")

    def test_typos_are_found_but_close(self):
        for query in ["invocie", "pasport", "contrct", "recipt"]:
            matches = rank(query, FILES)
            self.assertTrue(matches and all(close for _, close in matches), query)
        self.assertEqual(top("invocie")[0], "invoice.pdf")
        self.assertEqual(top("contrct")[0], "contract_apartment_signed.pdf")

    def test_exact_before_close(self):
        tax = rank("tax", FILES)
        self.assertEqual([(file["name"], close) for file, close in tax[:2]], [("tax-receipts.md", False), ("Tax return 2025.pdf", False)])
        self.assertEqual((tax[-1][0]["name"], tax[-1][1]), ("fax-cover.docx", True))

    def test_no_match(self):
        for query in ["dentist", "xyz", "a", "", "   ", "2027"]:
            self.assertEqual(top(query), [], query)

    def test_edit_distance(self):
        for a, b, distance in [("invoice", "invoice", 0), ("invocie", "invoice", 1), ("invoce", "invoice", 1), ("tax", "fax", 1),
                               ("invoice", "invoiec2", 2), ("", "abc", 3)]:
            self.assertEqual(edits(a, b), distance, (a, b))


class NewToolTests(unittest.TestCase):
    # Every call the model can write for the new tools passes the grammar's twin and reaches the phone with typed values.
    def test_calls_parse(self):
        allowed = re.compile(grammar.call_pattern())
        for text, args in [(call("phone_status"), {}),
                           (call("convert", value="2.5", from_unit="cup", to_unit="ml"), {"value": 2.5, "from_unit": "cup", "to_unit": "ml"}),
                           (call("add_to_list", list="shopping", items=["oat milk", "eggs"]), {"list": "shopping", "items": ["oat milk", "eggs"]}),
                           (call("delete_notes", ids=[2, 3]), {"ids": [2, 3]}),
                           (call("do_not_disturb", on=True), {"on": True}),
                           (call("time_in", place="New York", at="15:00"), {"place": "New York", "at": "15:00"})]:
            self.assertTrue(allowed.fullmatch(text), text)
            self.assertEqual(eval.parse_call(text)[1], args)
        for text in [call("add_to_list", list="shopping", items=["milk"]).replace('["milk"]', "milk, eggs"),
                     call("convert", value="five", from_unit="mi", to_unit="km"),
                     call("convert", value="5", from_unit="miles", to_unit="km"), call("phone_status", extra="1")]:
            self.assertIsNone(allowed.fullmatch(text), text)

    def test_convert_and_time(self):
        p = phone()
        self.assertEqual(p.run("convert", {"value": 5.0, "from_unit": "mi", "to_unit": "km"}), "5 mi = 8.05 km")
        self.assertEqual(p.run("convert", {"value": 350.0, "from_unit": "fahrenheit", "to_unit": "celsius"}), "350 fahrenheit = 176.67 celsius")
        self.assertTrue(p.run("convert", {"value": 2.0, "from_unit": "kg", "to_unit": "km"}).startswith("Error:"))
        self.assertEqual(p.run("time_in", {"place": "Tokyo"}), "Tokyo: Wednesday 2026-11-18 18:00 now, 8 hours ahead of here.")
        self.assertEqual(p.run("time_in", {"place": "New York", "at": "15:00"}),
                         "New York: Wednesday 2026-11-18 09:00 when it is 15:00 here, 6 hours behind here.")
        self.assertIn("4.5 hours ahead", p.run("time_in", {"place": "Mumbai"}))
        self.assertTrue(p.run("time_in", {"place": "Atlantis"}).startswith("Error:"))

    # "To-do", "todo list" and "to do" are one list; an item is on it once; a missing item is an error that shows the list.
    def test_lists(self):
        p = phone(lists=[{"name": "To-do", "items": ["call the plumber"]}])
        self.assertEqual(p.run("add_to_list", {"list": "todo list", "items": ["Call the plumber", "pay rent"]}),
                         "Already on the list: Call the plumber. To-do: call the plumber, pay rent")
        self.assertEqual(p.run("remove_from_list", {"list": "to do", "items": ["plumber"]}),
                         "Error: not on the list: plumber. To-do: call the plumber, pay rent")
        self.assertEqual(p.run("remove_from_list", {"list": "to do", "items": ["call the plumber"]}), "To-do: pay rent")
        self.assertEqual(p.run("add_to_list", {"list": "Packing", "items": ["passport"]}), "Packing: passport")
        self.assertEqual(p.run("show_list", {}), "To-do: 1 items\nPacking: 1 items")
        self.assertTrue(p.run("show_list", {"list": "shopping"}).startswith("Error: no list called 'shopping'. Lists: To-do, Packing."))

    # Notes and reminders get ids, and a delete must use ids a search has shown.
    def test_ids(self):
        p = phone(notes=[{"text": "Car plate"}, {"text": "Bike lock code 4471"}])
        self.assertEqual(p.run("find_notes", {"query": "bike"}), "id 2: Bike lock code 4471")
        self.assertEqual(p.run("delete_notes", {"ids": [9]}), "Error: no note with id 9.")
        self.assertEqual(p.run("delete_notes", {"ids": [2]}), "Deleted:\nid 2: Bike lock code 4471")
        self.assertEqual(p.run("add_reminder", {"text": "Call the bank", "in_minutes": 30}), "Reminder set for 2026-11-18 10:30.")
        self.assertEqual(p.run("find_reminders", {}), "id 1: Call the bank, Wednesday 2026-11-18 10:30")
        found = {"tool": "find_notes", "args": {"query": "bike"}, "result": "id 2: Bike lock code 4471"}
        delete = {"tool": "delete_notes", "args": {"ids": [2]}, "result": "Deleted:\nid 2: Bike lock code 4471"}
        self.assertTrue(eval.grounded_actions([found, delete]))
        self.assertFalse(eval.grounded_actions([delete]))

    # A file's id is its place among the files found in this chat; only .txt and .md can be read.
    def test_files(self):
        p = phone(files=FILES + [{"name": "long.txt", "folder": "Documents/", "text": "x" * 2500}])
        self.assertEqual(p.run("find_files", {"query": "invocie"}).splitlines()[0], "1: invoice.pdf (Documents/), close match")
        self.assertEqual(p.run("find_files", {"query": "todo"}), "6: todo.md (Documents/)")
        self.assertEqual(p.run("read_file", {"id": 6}), "Total: 412.50 EUR")
        self.assertEqual(p.run("read_file", {"id": 1}), "Error: invoice.pdf isn't a text file: only .txt and .md can be read.")
        self.assertEqual(p.run("read_file", {"id": 7}), "Error: no file with id 7: search with find_files first.")
        self.assertEqual(p.run("find_files", {"query": "warranty"}), 'No file name matches "warranty".')
        p.run("find_files", {"query": "long"})
        self.assertTrue(p.run("read_file", {"id": 7}).endswith("\n(first 2000 characters; the file goes on)"))
        self.assertEqual(p.run("open_file", {"id": 1}), "Opened invoice.pdf.")
        self.assertEqual(p.state["opened"], [{"tool": "open_file", "id": 1, "name": "invoice.pdf"}])
        self.assertTrue(p.run("web_search", {"query": "weather"}).startswith("Error: Hven is in the background"))

    def test_status_and_notifications(self):
        p = phone(notifications=[{"app": "Signal", "from": "Anna", "time": "09:41", "text": "Still on for lunch?"}])
        self.assertEqual(p.run("do_not_disturb", {"on": True}), "Do not disturb on.")
        self.assertEqual(p.run("do_not_disturb", {"on": True}), "Do not disturb is already on.")
        self.assertEqual(p.run("phone_status", {}), "Battery 80%, not charging. Wi-Fi on. Bluetooth off. Do not disturb on. "
                                                    "Media volume 50%. Free storage 23 GB.")
        self.assertEqual(p.run("read_notifications", {"app": "signal"}), "Signal, Anna, 09:41: Still on for lunch?")
        self.assertEqual(p.run("read_notifications", {"app": "WhatsApp"}), "No notifications from WhatsApp.")
        self.assertEqual(p.run("add_contact", {"name": "Dr. Weber", "number": "030 1234 5678"}), "New contact ready to save: Dr. Weber, 03012345678.")

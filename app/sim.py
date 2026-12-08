# The fake phone: calendar, contacts, notes, reminders, lists, files, notifications, clock, media, and a log of
# what was opened.
# Each tool works like its Android version and returns the text the model reads back. Used to score the eval,
# check generated training data, and later as the RL reward.

import ast
import copy
import operator
import re
import unicodedata
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo, available_timezones

from app.files import MAX_RESULTS, READ_LIMIT, TEXT_EXTENSIONS, rank
from app.prompt import load_tools

TOOLS = {t["name"]: t for t in load_tools()}

# A phone with nothing on it. A case's state replaces any of these keys.
EMPTY_STATE = {
    "events": [],      # {"id", "title", "date", "start": "HH:MM" or None (all day), "duration_minutes", "repeat",
                       #  "skip": dates a repeating one doesn't happen on (optional)}
    "contacts": [],    # {"name", "phone", "email" or None}
    "notes": [],       # {"id", "text"}; a case may leave the ids out
    "reminders": [],   # {"id", "text", "date", "time"}; a case may leave the ids out
    "lists": [],       # {"name", "items": [text, ...]}: shopping, to-do...
    "alarms": [],      # {"time": "HH:MM", "days": weekdays it repeats on, empty = once}
    "timers": [],      # seconds
    "media": {"playing": True, "track": 1, "volume": 50},
    "flashlight": False,
    "dnd": False,      # do not disturb
    "status": {"battery": 80, "charging": False, "wifi": True, "bluetooth": False, "free_gb": 23},  # for phone_status
    "time_zone": "Europe/Rome",
    "notifications": [],  # {"app", "from", "time": "HH:MM", "text"}, newest first
    "files": [],       # {"name", "folder", "text": what a .txt or .md holds}: the folders shared with Hven
    "apps": ["Calendar", "Camera", "Clock", "Contacts", "Firefox", "Gallery", "Messages", "Organic Maps", "Phone", "Signal"],
    "opened": [],      # other apps Hven opened: {"tool", ...arguments}
}


class ToolError(Exception):
    pass


class Phone:
    def __init__(self, state: dict, now: datetime):
        self.state = copy.deepcopy(EMPTY_STATE) | copy.deepcopy(state)
        self.now = now
        # Once Hven opens another app it's in the background until the user's next message,
        # and Android won't let it open a second one.
        self.in_background = False
        for kind in ("notes", "reminders"):
            for number, item in enumerate(self.state[kind], 1):
                item.setdefault("id", number)
        # Files find_files has listed in this chat: a file's id is its place here, as in the app.
        self.found = []

    # Runs one tool call and returns what the model reads back. Bad values come back as an error line.
    def run(self, name: str, args: dict) -> str:
        if self.in_background and TOOLS[name]["hven"]["opens_app"]:
            return "Error: Hven is in the background, so it can't open another app."
        if "number" in args:
            # Android dials "+1 (415) 555-0132" and "+14155550132" alike.
            args = args | {"number": re.sub(r"[^0-9+]", "", args["number"])}
        if name == "draft_message":
            args = {"app": "sms"} | args  # the log shows the app that opens, named or not
        try:
            result = getattr(self, "tool_" + name)(**args)
        except ToolError as e:
            return f"Error: {e}"
        except TypeError:
            return "Error: missing or unknown parameters."
        if TOOLS[name]["hven"]["opens_app"]:
            shown = {"name": self.found[args["id"] - 1]["name"]} if name == "open_file" else {}
            self.state["opened"].append({"tool": name, **args, **shown})
            self.in_background = True
        return result

    def tool_set_timer(self, hours=0, minutes=0, seconds=0):
        total = hours * 3600 + minutes * 60 + seconds
        if not 1 <= total <= 86400:
            raise ToolError("a timer must last between 1 second and 24 hours.")
        self.state["timers"].append(total)
        return f"Timer started: {total // 3600} h {total % 3600 // 60} min {total % 60} s."

    def tool_set_alarm(self, hour, minute, days=None):
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ToolError("hour must be 0-23 and minute 0-59.")
        self.state["alarms"].append({"time": f"{hour:02}:{minute:02}", "days": days or []})
        return f"Alarm set for {hour:02}:{minute:02}" + (f", every {', '.join(days)}." if days else ".")

    # Events day by day, each day by start time (all-day first), as calendar apps list them.
    # With a query, only events whose title has all its words, as find_contact matches names.
    def tool_find_events(self, from_date, to_date=None, query=None):
        start, end = parse_date(from_date), parse_date(to_date or from_date)
        if (end - start).days > 400:
            raise ToolError("search at most 400 days at a time.")
        words = fold(query or "").split()
        lines = []
        for offset in range((end - start).days + 1):
            day = start + timedelta(days=offset)
            on_day = sorted((e for e in self.state["events"] if occurs(e, day) and all(w in fold(e["title"]) for w in words)),
                            key=lambda e: e["start"] or "")
            lines += [event_line(e, day) for e in on_day]
        return "\n".join(lines) or (f"No events match '{query}'." if query else "No events.")

    def tool_add_event(self, title, date, start=None, duration_minutes=60, repeat=None):
        parse_date(date)
        if start is not None:
            parse_time(start)
        event = {"id": max((e["id"] for e in self.state["events"]), default=0) + 1, "title": title, "date": date,
                 "start": start, "duration_minutes": duration_minutes if start else None, "repeat": repeat}
        self.state["events"].append(event)
        return "Added: " + event_line(event)

    def tool_edit_events(self, ids, title=None, date=None, start=None, duration_minutes=None,
                         shift_days=0, shift_minutes=0):
        events = self.by_id("events", ids)
        for e in events:
            new_start = start or e["start"]
            moved = datetime.combine(parse_date(date or e["date"]), parse_time(new_start or "00:00"))
            moved += timedelta(days=shift_days, minutes=shift_minutes)
            e["date"], e["start"] = moved.date().isoformat(), moved.strftime("%H:%M") if new_start else None
            if title is not None:
                e["title"] = title
            if duration_minutes is not None:
                e["duration_minutes"] = duration_minutes
            if e["start"] and e["duration_minutes"] is None:
                e["duration_minutes"] = 60
        return "Changed:\n" + "\n".join(event_line(e) for e in events)

    # With a date, a repeating event loses only that day (an exception, as Android's calendar stores it).
    def tool_delete_events(self, ids, date=None):
        events = self.by_id("events", ids)
        day = parse_date(date) if date else None
        lines = []
        for e in events:
            if day and e.get("repeat"):
                e["skip"] = e.get("skip", []) + [day.isoformat()]
                lines.append(event_line(e, day) + ", this day only")
            else:
                self.state["events"].remove(e)
                lines.append(event_line(e))
        return "Deleted:\n" + "\n".join(lines)

    def tool_find_contact(self, name):
        words = fold(name).split()
        found = [c for c in self.state["contacts"] if all(w in fold(c["name"]) for w in words)]
        lines = [f"{c['name']}: phone {c['phone']}, email {c['email'] or 'none'}" for c in found]
        return "\n".join(lines) or f"No contact matches '{name}'."

    def tool_call(self, number):
        return f"Calling {number}."

    def tool_draft_message(self, text, number=None, app="sms"):
        return f"Message ready in {app}, " + (f"on the chat with {number}." if number else "the user picks the chat.")

    def tool_draft_email(self, body, to=None, subject=None):
        return f"Email {'to ' + to if to else 'without a recipient'} ready in the email app."

    # The contacts app opens with the form filled in; nothing is saved until the user presses save.
    def tool_add_contact(self, name, number, email=None):
        return f"New contact ready to save: {name}, {number}" + (f", {email}." if email else ".")

    # At a date and time, or in some minutes from now (so the model never adds times up).
    def tool_add_reminder(self, text, date=None, time=None, in_minutes=None):
        if in_minutes is not None and (date or time):
            raise ToolError("give in_minutes, or date and time, not both.")
        if in_minutes is not None:
            if not 1 <= in_minutes <= 1440:
                raise ToolError("in_minutes must be 1 to 1440.")
            when = self.now + timedelta(minutes=in_minutes)
        elif date and time:
            when = datetime.combine(parse_date(date), parse_time(time))
        else:
            raise ToolError("give a date and time, or in_minutes.")
        if when <= self.now:
            raise ToolError("that time has already passed.")
        date, time = when.date().isoformat(), when.strftime("%H:%M")
        self.state["reminders"].append({"id": next_id(self.state["reminders"]), "text": text, "date": date, "time": time})
        return f"Reminder set for {date} {time}."

    # Soonest first; with a query, only reminders whose text has all its words.
    def tool_find_reminders(self, query=None):
        words = fold(query or "").split()
        found = sorted((r for r in self.state["reminders"] if all(w in fold(r["text"]) for w in words)),
                       key=lambda r: (r["date"], r["time"]))
        return "\n".join(map(reminder_line, found)) or (f"No reminders match '{query}'." if query else "No reminders.")

    def tool_delete_reminders(self, ids):
        gone = self.by_id("reminders", ids)
        self.state["reminders"] = [r for r in self.state["reminders"] if r["id"] not in ids]
        return "Deleted:\n" + "\n".join(map(reminder_line, gone))

    def tool_add_note(self, text):
        self.state["notes"].append({"id": next_id(self.state["notes"]), "text": text})
        return "Note saved."

    def tool_find_notes(self, query):
        words = fold(query).split()
        found = [note_line(n) for n in self.state["notes"] if all(w in fold(n["text"]) for w in words)]
        return "\n".join(found) or "No notes match."

    def tool_delete_notes(self, ids):
        gone = self.by_id("notes", ids)
        self.state["notes"] = [n for n in self.state["notes"] if n["id"] not in ids]
        return "Deleted:\n" + "\n".join(map(note_line, gone))

    # A new name starts a new list; an item is on a list only once.
    def tool_add_to_list(self, list, items):
        found = self.list_named(list)
        if found is None:
            found = {"name": list.strip(), "items": []}
            self.state["lists"].append(found)
        already = [i.strip() for i in items if fold(i.strip()) in map(fold, found["items"])]
        for item in items:
            if fold(item.strip()) not in map(fold, found["items"]):
                found["items"].append(item.strip())
        return (f"Already on the list: {', '.join(already)}. " if already else "") + list_line(found)

    def tool_remove_from_list(self, list, items):
        found = self.list_named(list, required=True)
        missing = [i for i in items if fold(i.strip()) not in map(fold, found["items"])]
        if missing:
            raise ToolError(f"not on the list: {', '.join(missing)}. {list_line(found)}")
        found["items"] = [i for i in found["items"] if fold(i) not in [fold(gone.strip()) for gone in items]]
        return list_line(found)

    def tool_show_list(self, list=None):
        if list is None:
            return "\n".join(f"{l['name']}: {len(l['items'])} items" for l in self.state["lists"]) or "No lists."
        return list_line(self.list_named(list, required=True))

    # The list with this name ("shopping list" is "Shopping"), or None; required: an error naming the lists there are.
    def list_named(self, name, required=False):
        found = next((l for l in self.state["lists"] if list_key(l["name"]) == list_key(name)), None)
        if found is None and required:
            names = ", ".join(l["name"] for l in self.state["lists"])
            raise ToolError(f"no list called '{name}'. " + (f"Lists: {names}." if names else "There are no lists yet."))
        return found

    def tool_open_app(self, name):
        if not any(name.lower() == a.lower() for a in self.state["apps"]):
            raise ToolError(f"no app called '{name}'. Installed: {', '.join(self.state['apps'])}.")
        return f"Opened {name}."

    def tool_navigate(self, destination):
        return f"Directions to {destination} opened."

    def tool_flashlight(self, on):
        if self.state["flashlight"] == on:
            return f"Flashlight is already {'on' if on else 'off'}."
        self.state["flashlight"] = on
        return f"Flashlight {'on' if on else 'off'}."

    def tool_open_settings(self, panel):
        return f"Opened the {panel} settings."

    def tool_do_not_disturb(self, on):
        if self.state["dnd"] == on:
            return f"Do not disturb is already {on_off(on)}."
        self.state["dnd"] = on
        return f"Do not disturb {on_off(on)}."

    def tool_phone_status(self):
        s = self.state["status"]
        return (f"Battery {s['battery']}%, {'charging' if s['charging'] else 'not charging'}. Wi-Fi {on_off(s['wifi'])}. "
                f"Bluetooth {on_off(s['bluetooth'])}. Do not disturb {on_off(self.state['dnd'])}. "
                f"Media volume {self.state['media']['volume']}%. Free storage {s['free_gb']} GB.")

    def tool_media_control(self, action):
        media = self.state["media"]
        if action in ("play", "pause"):
            media["playing"] = action == "play"
        else:
            media["track"] = max(1, media["track"] + (1 if action == "next" else -1))
        return "Done."

    def tool_volume(self, direction=None, percent=None):
        media = self.state["media"]
        if percent is not None:
            media["volume"] = percent
        elif direction is not None:
            media["volume"] += 10 if direction == "up" else -10
        else:
            raise ToolError("give a direction or a percent.")
        media["volume"] = max(0, min(100, media["volume"]))
        return f"Volume {media['volume']}%."

    def tool_play_music(self, query):
        return f"Playing {query}."

    def tool_calculate(self, expression):
        value = evaluate(expression)
        return f"{expression} = {round(value, 6)}"

    def tool_days_until(self, date):
        days = (parse_date(date) - self.now.date()).days
        return f"{days} days from today to {date}."

    # "5 mi = 8.05 km". Temperatures have their own rule; other units go through their kind's base unit.
    def tool_convert(self, value, from_unit, to_unit):
        if {from_unit, to_unit} == {"celsius", "fahrenheit"}:
            result = value * 9 / 5 + 32 if to_unit == "fahrenheit" else (value - 32) * 5 / 9
        elif from_unit == to_unit:
            result = value
        else:
            kind = next((units for units in UNITS.values() if from_unit in units and to_unit in units), None)
            if kind is None:
                raise ToolError(f"can't convert {from_unit} to {to_unit}: they measure different things.")
            result = value * kind[from_unit] / kind[to_unit]
        return f"{tidy(value)} {from_unit} = {tidy(result)} {to_unit}"

    # The time there when it is `at` here today, or now: "Tokyo: Wednesday 2026-11-18 18:00 now, 8 hours ahead of here."
    def tool_time_in(self, place, at=None):
        local = datetime.combine(self.now.date(), parse_time(at)) if at else self.now
        here = local.replace(tzinfo=ZoneInfo(self.state["time_zone"]))
        there = here.astimezone(zone_of(place))
        hours = (there.utcoffset() - here.utcoffset()).total_seconds() / 3600
        gap = "the same time as here" if hours == 0 else \
            f"{tidy(abs(hours))} hour{'' if abs(hours) == 1 else 's'} {'ahead of' if hours > 0 else 'behind'} here"
        when = f"when it is {at} here" if at else "now"
        return f"{place}: {there.strftime('%A')} {there.date().isoformat()} {there.strftime('%H:%M')} {when}, {gap}."

    def tool_web_search(self, query):
        return f"Web search for '{query}' opened in the browser."

    def tool_read_notifications(self, app=None):
        found = [n for n in self.state["notifications"] if app is None or fold(app) in fold(n["app"])]
        lines = [f"{n['app']}, {n['from']}, {n['time']}: {n['text']}" for n in found]
        return "\n".join(lines) or (f"No notifications from {app}." if app else "No notifications.")

    # The best matches, one per line, e.g. "3: march-invoice.txt (Documents/Invoices/)"; ", close match" = found with typos.
    def tool_find_files(self, query):
        if not query.strip():
            return "No file name to search for."
        ranked = rank(query, self.state["files"])
        if not ranked:
            return f'No file name matches "{query}".'
        lines = []
        for file, close in ranked[:MAX_RESULTS]:
            self.found.append(file)
            lines.append(f"{len(self.found)}: {file['name']} ({file['folder']})" + (", close match" if close else ""))
        more = len(ranked) - MAX_RESULTS
        return "\n".join(lines) + (f"\n{more} more not shown." if more > 0 else "")

    # The start of a found .txt or .md file, at most READ_LIMIT characters.
    def tool_read_file(self, id):
        file = self.found_file(id)
        name = file["name"]
        if "." not in name or name.rpartition(".")[2].lower() not in TEXT_EXTENSIONS:
            raise ToolError(f"{name} isn't a text file: only .txt and .md can be read.")
        text = file.get("text") or ""
        if not text.strip():
            return f"{name} is empty."
        return text[:READ_LIMIT] + f"\n(first {READ_LIMIT} characters; the file goes on)" if len(text) > READ_LIMIT else text

    def tool_open_file(self, id):
        return f"Opened {self.found_file(id)['name']}."

    # The file find_files listed under this id in this chat.
    def found_file(self, id):
        if not 1 <= id <= len(self.found):
            raise ToolError(f"no file with id {id}: search with find_files first.")
        return self.found[id - 1]

    # The events, notes or reminders with these ids, or an error naming the missing ones.
    def by_id(self, kind, ids):
        items = [i for i in self.state[kind] if i["id"] in ids]
        missing = set(ids) - {i["id"] for i in items}
        if missing:
            raise ToolError(f"no {kind[:-1]} with id {', '.join(map(str, sorted(missing)))}.")
        return items


# Lowercase without accents, for searches: "Lucía" and "lucia" match, as in Android's contact search.
# A few letters have no accent to strip, so they're mapped by hand (ı, ł, ø, đ, ß).
def fold(text: str) -> str:
    text = text.lower().translate(str.maketrans({"ı": "i", "ł": "l", "ø": "o", "đ": "d", "ß": "ss"}))
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def on_off(flag: bool) -> str:
    return "on" if flag else "off"


def next_id(items: list[dict]) -> int:
    return max((i["id"] for i in items), default=0) + 1


# "id 2: Call the bank, Friday 2026-11-20 09:00"
def reminder_line(r: dict) -> str:
    return f"id {r['id']}: {r['text']}, {parse_date(r['date']).strftime('%A')} {r['date']} {r['time']}"


# "id 2: Bike lock code 4471"
def note_line(n: dict) -> str:
    return f"id {n['id']}: {n['text']}"


# "Shopping: milk, eggs, coffee"
def list_line(l: dict) -> str:
    return f"{l['name']}: {', '.join(l['items']) or 'no items.'}"


# How list names are compared: no case, accents or punctuation, and no "list" at the end:
# "To-do", "todo list" and "to do" are one list.
def list_key(name: str) -> str:
    return re.sub(r"[\W_]+", "", fold(name.strip()).removesuffix("list"))


# A number as people write it: 2 decimals from 1 up, 6 below, no trailing zeros ("8.05", "0.004929", "5").
def tidy(x: float) -> str:
    text = f"{x:.2f}" if abs(x) >= 1 else f"{x:.6f}"
    return text.rstrip("0").rstrip(".")


# Units of tools.json by kind, each as how many of the kind's base unit it is (cup, pt and gal are US).
UNITS = {
    "length": {"mm": 0.001, "cm": 0.01, "m": 1, "km": 1000, "in": 0.0254, "ft": 0.3048, "yd": 0.9144, "mi": 1609.344},
    "weight": {"g": 1, "kg": 1000, "oz": 28.349523125, "lb": 453.59237},
    "volume": {"ml": 1, "l": 1000, "tsp": 4.92892159375, "tbsp": 14.78676478125, "floz": 29.5735295625,
               "cup": 236.5882365, "pt": 473.176473, "gal": 3785.411784},
    "speed": {"kmh": 1, "mph": 1.609344},
}

# Time zones by the city in their name ("Asia/Tokyo" → "tokyo"), plus cities people ask about that have no zone
# of their own. The app needs the same aliases; its zone names come from the same database (java.time).
CITY_ZONES = {fold(zone.rpartition("/")[2].replace("_", " ")): zone
              for zone in sorted(available_timezones(), reverse=True) if not zone.startswith(("Etc/", "posix/", "right/"))}
ZONE_ALIASES = {
    "san francisco": "America/Los_Angeles", "seattle": "America/Los_Angeles", "las vegas": "America/Los_Angeles",
    "san diego": "America/Los_Angeles", "washington": "America/New_York", "boston": "America/New_York",
    "miami": "America/New_York", "atlanta": "America/New_York", "philadelphia": "America/New_York",
    "houston": "America/Chicago", "dallas": "America/Chicago", "montreal": "America/Toronto", "ottawa": "America/Toronto",
    "rio de janeiro": "America/Sao_Paulo", "brasilia": "America/Sao_Paulo", "milan": "Europe/Rome",
    "naples": "Europe/Rome", "florence": "Europe/Rome", "venice": "Europe/Rome", "turin": "Europe/Rome",
    "munich": "Europe/Berlin", "frankfurt": "Europe/Berlin", "hamburg": "Europe/Berlin", "barcelona": "Europe/Madrid",
    "geneva": "Europe/Zurich", "lyon": "Europe/Paris", "marseille": "Europe/Paris", "porto": "Europe/Lisbon",
    "edinburgh": "Europe/London", "manchester": "Europe/London", "saint petersburg": "Europe/Moscow",
    "ankara": "Europe/Istanbul", "abu dhabi": "Asia/Dubai", "doha": "Asia/Qatar", "jeddah": "Asia/Riyadh",
    "beijing": "Asia/Shanghai", "shenzhen": "Asia/Shanghai", "guangzhou": "Asia/Shanghai", "osaka": "Asia/Tokyo",
    "kyoto": "Asia/Tokyo", "mumbai": "Asia/Kolkata", "delhi": "Asia/Kolkata", "new delhi": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata", "chennai": "Asia/Kolkata", "hanoi": "Asia/Ho_Chi_Minh", "islamabad": "Asia/Karachi",
    "lahore": "Asia/Karachi", "cape town": "Africa/Johannesburg", "wellington": "Pacific/Auckland",
}


# The time zone of a city, or an error asking for a major one.
def zone_of(place: str) -> ZoneInfo:
    key = fold(place.strip())
    if key not in ZONE_ALIASES and key not in CITY_ZONES:
        raise ToolError(f"no time zone known for '{place}': give a major city.")
    return ZoneInfo(ZONE_ALIASES.get(key) or CITY_ZONES[key])


# One event on one day, e.g. "id 3: Dentist, Thursday 2026-11-19 10:00, 60 min"
# or "id 8: Anna's birthday, Thursday 2026-11-26, all day, repeats yearly".
def event_line(e: dict, day: date | None = None) -> str:
    day = day or parse_date(e["date"])
    when = f"{e['start']}, {e['duration_minutes']} min" if e["start"] else "all day"
    repeat = f", repeats {e['repeat']}" if e.get("repeat") else ""
    return f"id {e['id']}: {e['title']}, {day.strftime('%A')} {day.isoformat()} {when}{repeat}"


# True if the event happens on that day, counting repeats.
def occurs(e: dict, day: date) -> bool:
    first = parse_date(e["date"])
    repeat = e.get("repeat")
    if day < first or (not repeat and day != first) or day.isoformat() in e.get("skip", []):
        return False
    return (not repeat or repeat == "daily" or (repeat == "weekdays" and day.weekday() < 5)
            or (repeat == "weekly" and day.weekday() == first.weekday())
            or (repeat == "monthly" and day.day == first.day)
            or (repeat == "yearly" and (day.month, day.day) == (first.month, first.day)))


def parse_date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise ToolError(f"'{text}' is not a real date.")


def parse_time(text: str) -> time:
    try:
        return time.fromisoformat(text)
    except ValueError:
        raise ToolError(f"'{text}' is not a real time.")


OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
             ast.Mod: operator.mod, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}


# Arithmetic only: numbers, + - * / % ** and brackets. Anything else is an error, never executed.
def evaluate(expression: str) -> float:
    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            if isinstance(node.op, ast.Pow) and abs(walk(node.right)) > 100:
                raise ToolError("exponent too large.")
            return OPERATORS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](walk(node.operand))
        raise ToolError(f"can't compute '{expression}'.")

    try:
        return walk(ast.parse(expression, mode="eval").body)
    except (SyntaxError, ZeroDivisionError, OverflowError):
        raise ToolError(f"can't compute '{expression}'.")

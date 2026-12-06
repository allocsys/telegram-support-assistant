"""Owner-only Access screen (the 🔑 Access button in the main menu).

Create invite codes, list and revoke them, list and revoke people, set the
passphrase. A button front end for the same calls as /invite, /invites,
/revokeinvite, /grants, /revoke and /passphrase (those commands keep working).

Screens are (text, rows) pairs like the other menu screens, built on every tap
(the lists change) and never cached. handle() makes blocking store calls, so
main.py runs it with asyncio.to_thread.
"""
from __future__ import annotations

from .buttons import Row, label

MAX_ROWS = 20  # most invite / people buttons on one screen

BACK_ACCESS: Row = [("⬅️ Back", "acc:home")]
BACK_MENU: Row = [("⬅️ Back", "menu:home")]


def _when(iso: object) -> str:
    s = str(iso)
    return f"{s[:10]} {s[11:16]} UTC"


def _back(text: str):
    return text, [BACK_ACCESS]


def home(access, note: str = ""):
    people = len(access.list_users())
    codes = len(access.list_invites())
    gate = f"on, passphrase: {access.passphrase_source()}" if access.enabled() else "off (ACCESS_GATE=off)"
    lines = [f"🔑 Access\nGate: {gate}\nPeople: {people}. Open codes: {codes}."]
    if not access.persistent():
        lines.append("No Postgres: people and codes reset on restart.")
    rows = [
        [("🎟 User code", "acc:new:user"), ("🛡 Admin code", "acc:new:admin")],
        [(f"📨 Codes ({codes})", "acc:invites"), (f"👥 People ({people})", "acc:people")],
        [("🔑 Set passphrase", "acc:pass")],
        BACK_MENU,
    ]
    return (f"{note}\n\n" if note else "") + "\n".join(lines), rows


def new_code(access, role: str):
    if not access.enabled():
        return _back("The gate is off (ACCESS_GATE=off), so codes are not needed.")
    try:
        invite = access.create_invite(role)
    except Exception as exc:
        return _back(f"Could not create the code: {exc}")
    text = (
        f"New {invite['role']} code:\n\n{invite['code']}\n\n"
        f"Works once, for one person. Expires in {invite['hours']} h. "
        "Send it to them; they paste it here in a private chat. "
        "It is shown only now: leaving this screen hides it."
    )
    rows = [
        [("🎟 Another user code", "acc:new:user"), ("🛡 Another admin code", "acc:new:admin")],
        BACK_ACCESS,
    ]
    return text, rows


def invites(access, note: str = ""):
    open_codes = access.list_invites()
    head = f"{note}\n\n" if note else ""
    if not open_codes:
        return _back(f"{head}No unused invite codes.")
    rows = [
        [(label(f"✖ {i['role']} · expires {_when(i['expiresAt'])}"), f"acc:rinv:{i['id']}")]
        for i in open_codes[:MAX_ROWS]
    ]
    rows.append(BACK_ACCESS)
    more = f" Showing the first {MAX_ROWS}." if len(open_codes) > MAX_ROWS else ""
    return f"{head}Unused codes (tap one to revoke it).{more}", rows


def people(access, note: str = ""):
    users = access.list_users()
    head = f"{note}\n\n" if note else ""
    if not users:
        return _back(f"{head}No one has been granted access yet.")
    rows = [
        [(label(f"✖ {u.get('name') or 'id ' + str(u['id'])} · {u.get('role') or 'user'}"), f"acc:rusr:{u['id']}")]
        for u in users[:MAX_ROWS]
    ]
    rows.append(BACK_ACCESS)
    more = f" Showing the first {MAX_ROWS}; /grants lists all." if len(users) > MAX_ROWS else ""
    return f"{head}People with access (tap one to revoke).{more}", rows


def handle(access, parsed: dict, user_id):
    """One Access tap -> (text, rows). parsed comes from buttons.parse_callback."""
    action = parsed["action"]
    if action != "pass":  # any other tap cancels a pending "send the new passphrase" step
        access.disarm(user_id)
    if action == "new":
        return new_code(access, parsed["role"])
    if action == "invites":
        return invites(access)
    if action == "people":
        return people(access)
    if action == "pass":
        access.arm(user_id)
        return _back(
            "Send the new passphrase now, as a message in this chat (at least 8 characters). "
            "I will delete it. Tap Back to cancel."
        )
    if action == "rinv":
        try:
            removed = access.revoke_invite(parsed["id"])
        except Exception as exc:
            return invites(access, f"Could not revoke: {exc}")
        return invites(access, f"Code {parsed['id']} revoked." if removed else "That code is already used, expired or revoked.")
    if action == "rusr":
        try:
            removed = access.revoke(parsed["id"])
        except Exception as exc:
            return people(access, f"Could not revoke: {exc}")
        return people(access, f"Access revoked for {parsed['id']}." if removed else f"No granted person with id {parsed['id']}.")
    return home(access)

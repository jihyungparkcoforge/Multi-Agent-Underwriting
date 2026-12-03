"""Persist a referral and its public UUID in one SQLite transaction."""

from uuid import uuid4

from underwriting.case_memory import CaseRun


def open_ticket(run: CaseRun, facts: str, reason: str) -> tuple[int, str]:
    with run.connection() as db:
        # Serialize the lookup and insert so concurrent retries share the same open ticket.
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS review_tickets (
            id INTEGER PRIMARY KEY, case_id TEXT NOT NULL, run_id TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open', created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            facts TEXT NOT NULL, reason TEXT NOT NULL, UNIQUE(case_id, run_id))""")
        # Older databases keep their original ticket numbers and receive a UUID on first reuse.
        db.execute("""CREATE TABLE IF NOT EXISTS ticket_keys (
            ticket_id INTEGER PRIMARY KEY REFERENCES review_tickets(id),
            uuid TEXT NOT NULL UNIQUE)""")

        db.execute("""CREATE TABLE IF NOT EXISTS ticket_events (
            ticket_id INTEGER NOT NULL REFERENCES review_tickets(id), run_id TEXT NOT NULL,
            facts TEXT NOT NULL, reason TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (ticket_id, run_id))""")

        existing = db.execute(
            """SELECT t.id FROM review_tickets t
               LEFT JOIN ticket_events e ON e.ticket_id=t.id AND e.run_id=?
               WHERE t.case_id=? AND (t.run_id=? OR e.run_id IS NOT NULL OR t.status='open')
               ORDER BY (t.run_id=? OR e.run_id IS NOT NULL) DESC, t.id LIMIT 1""",
            (run.run_id, run.case_id, run.run_id, run.run_id),
        ).fetchone()
        if existing:
            ticket_id = existing[0]
        else:
            ticket_id = db.execute(
                "INSERT INTO review_tickets(case_id,run_id,facts,reason) VALUES (?,?,?,?) "
                "RETURNING id",
                (run.case_id, run.run_id, facts, reason),
            ).fetchone()[0]

        db.execute(
            "INSERT INTO ticket_keys VALUES (?,?) ON CONFLICT(ticket_id) DO NOTHING",
            (ticket_id, str(uuid4())),
        )
        # Recover the original event for tickets opened before history was recorded.
        db.execute(
            """INSERT INTO ticket_events(ticket_id, run_id, facts, reason, created_at)
               SELECT id, run_id, facts, reason, created_at FROM review_tickets WHERE id=?
               ON CONFLICT(ticket_id, run_id) DO NOTHING""",
            (ticket_id,),
        )
        db.execute(
            """INSERT INTO ticket_events(ticket_id, run_id, facts, reason) VALUES (?,?,?,?)
               ON CONFLICT(ticket_id, run_id) DO NOTHING""",
            (ticket_id, run.run_id, facts, reason),
        )
        public_id = db.execute(
            "SELECT uuid FROM ticket_keys WHERE ticket_id=?", (ticket_id,)
        ).fetchone()[0]
        return ticket_id, public_id

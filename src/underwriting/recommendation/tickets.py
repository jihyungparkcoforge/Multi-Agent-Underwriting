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

        existing = db.execute(
            """SELECT id FROM review_tickets WHERE case_id=? AND (run_id=? OR status='open')
               ORDER BY (run_id=?) DESC, id LIMIT 1""",
            (run.case_id, run.run_id, run.run_id),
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
        public_id = db.execute(
            "SELECT uuid FROM ticket_keys WHERE ticket_id=?", (ticket_id,)
        ).fetchone()[0]
        return ticket_id, public_id

-- Takes: something somebody said, its recording and what was written of it,
-- kept so that the web page and the phone see the same ones (`takes.rs`).
--
-- `key` is the client's name for the take, the millisecond it began, which
-- the phone already names its files by; it is unique per owner, and the API
-- calls it `id`. The recording is a file, `takes/<id>.<audio>`, by the row's
-- own id; `audio` is NULL until it has been sent.
--
-- `updated` is the client's clock, in milliseconds, at its last change:
-- what two copies of a take are compared by, so it is never the server's.
CREATE TABLE takes (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    owner      INTEGER REFERENCES users(id) ON DELETE CASCADE,
    key        TEXT NOT NULL,
    started    INTEGER NOT NULL,
    seconds    REAL NOT NULL DEFAULT 0,
    model      TEXT NOT NULL DEFAULT '',
    language   TEXT NOT NULL DEFAULT '',
    text       TEXT NOT NULL DEFAULT '',
    -- `live`, `file`, or empty for a take nothing has transcribed yet.
    how        TEXT NOT NULL DEFAULT '',
    -- Which server wrote the text, as the phone names it.
    server     TEXT NOT NULL DEFAULT '',
    -- JSON: the pauses heard, `[[from, to], …]` in seconds, and the timed
    -- segments of a transcript with timestamps, `[{start, end, text,
    -- speaker?}, …]`.
    pauses     TEXT,
    segments   TEXT,
    audio      TEXT,
    bytes      INTEGER NOT NULL DEFAULT 0,
    updated    INTEGER NOT NULL
) STRICT;

CREATE INDEX takes_by_owner ON takes (owner, started DESC);

from psycopg2.extras import RealDictCursor

from database.postgres import PostgresDB


class _FakeCursor:
    def __init__(self, cursor_factory=None):
        self.cursor_factory = cursor_factory
        self.executed = []
        self.rowcount = 2

    def execute(self, sql, params=None):
        self.executed.append((sql, params))

    def fetchall(self):
        if self.cursor_factory is RealDictCursor:
            return [{"content_id": "stuck-1", "name": "video", "retry_count": 0}]
        return [("stuck-1", "video", 0)]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeConnection:
    def __init__(self):
        self.cursor_instance = _FakeCursor()
        self.autocommit = False

    def cursor(self, cursor_factory=None):
        self.cursor_instance = _FakeCursor(cursor_factory=cursor_factory)
        return self.cursor_instance


class _FakePool:
    def __init__(self):
        self.connection = _FakeConnection()

    def getconn(self):
        return self.connection

    def putconn(self, conn, close=False):
        return None


def test_recover_stuck_tasks_marks_all_stuck_transient_rows_failed():
    db = object.__new__(PostgresDB)
    db._pool = _FakePool()

    recovered = db.recover_stuck_tasks(stuck_minutes=30)

    assert recovered == 2
    cursor = db._pool.connection.cursor_instance
    assert len(cursor.executed) == 1
    sql, params = cursor.executed[0]
    assert "UPDATE content_uploads" in sql
    assert "status IN ('processing', 'downloading')" in sql
    assert "retry_count" not in sql
    assert params == (30,)

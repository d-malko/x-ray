package memory_test

import (
	"context"
	"database/sql"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	_ "modernc.org/sqlite"

	"github.com/triageagent-dev/x-ray/v2/pkg/memory"
	"github.com/triageagent-dev/x-ray/v2/pkg/xray"
)

// storePathWrites are the items the WithStorePath tests write: distinct texts,
// so search by meaning tells them apart.
func storePathWrites() []xray.Write {
	texts := []string{
		"payments client retries failures three times with jitter",
		"during an outage page the platform team and open a bridge",
		"production deploys stop on friday afternoon",
		"the cache is warmed from the snapshot before traffic moves",
		"a slice closes only after its check passes in the task copy",
	}
	out := make([]xray.Write, 0, len(texts))
	for i, text := range texts {
		out = append(out, xray.Write{
			ID: fmt.Sprintf("item-%d", i), Kind: xray.KindOperationalPattern, Scope: xray.ScopePublic,
			Title: fmt.Sprintf("pattern %d", i), Content: text,
		})
	}
	return out
}

func searchIDs(t *testing.T, s *memory.Store, query string) []string {
	t.Helper()
	hits, err := s.Search(context.Background(), query, xray.WithLimit(3))
	require.NoError(t, err)
	ids := make([]string, 0, len(hits))
	for _, h := range hits {
		ids = append(ids, h.ID)
	}
	return ids
}

// filledStorePath writes storePathWrites to a fresh store file, closes it, and
// returns the path and the embedding endpoint (which counts into calls).
func filledStorePath(t *testing.T, calls *int) (path, endpoint string) {
	t.Helper()
	path = filepath.Join(t.TempDir(), "memory.db")
	endpoint = embeddingServer(t, calls)
	s := newStore(t, memory.WithEmbeddings(endpoint, "fake", 16), memory.WithStorePath(path))
	for _, w := range storePathWrites() {
		_, err := s.Upsert(context.Background(), w)
		require.NoError(t, err)
	}
	require.NoError(t, s.Close())
	return path, endpoint
}

// A restart on the same store file embeds nothing, and searches and counts as
// before.
func TestStorePathRestartNoEmbed(t *testing.T) {
	ctx := context.Background()
	var calls int
	path, endpoint := filledStorePath(t, &calls)
	require.GreaterOrEqual(t, calls, len(storePathWrites()), "each item was embedded on write")

	// The same items in memory only: what search must answer after the restart.
	var refCalls int
	ref := newStore(t, memory.WithEmbeddings(embeddingServer(t, &refCalls), "fake", 16))
	for _, w := range storePathWrites() {
		_, err := ref.Upsert(ctx, w)
		require.NoError(t, err)
	}

	calls = 0
	again := newStore(t, memory.WithEmbeddings(endpoint, "fake", 16), memory.WithStorePath(path))
	t.Cleanup(func() { _ = again.Close() })
	assert.Equal(t, 0, calls, "the restart embedded an item")

	require.NotEmpty(t, searchIDs(t, again, "incident"), "search by meaning found nothing")
	for _, query := range []string{"incident", "retries", "friday deploys"} {
		assert.Equal(t, searchIDs(t, ref, query), searchIDs(t, again, query), query)
	}
	want, err := ref.Summary(ctx)
	require.NoError(t, err)
	got, err := again.Summary(ctx)
	require.NoError(t, err)
	assert.Equal(t, want, got)
}

// After a restart, a change to one item's text embeds that item only, and the
// next restart embeds nothing.
func TestStorePathEditOneEmbed(t *testing.T) {
	ctx := context.Background()
	var calls int
	path, endpoint := filledStorePath(t, &calls)

	s := newStore(t, memory.WithEmbeddings(endpoint, "fake", 16), memory.WithStorePath(path))
	calls = 0
	edit := storePathWrites()[2]
	edit.Content = "production deploys stop on thursday evening"
	_, err := s.Upsert(ctx, edit)
	require.NoError(t, err)
	assert.Equal(t, 1, calls, "an edit of one item")
	require.NoError(t, s.Close())

	calls = 0
	again := newStore(t, memory.WithEmbeddings(endpoint, "fake", 16), memory.WithStorePath(path))
	t.Cleanup(func() { _ = again.Close() })
	assert.Equal(t, 0, calls, "the edited vector was not written back")
	got, err := again.Get(ctx, edit.ID)
	require.NoError(t, err)
	assert.Equal(t, edit.Content, got.Content)
}

// A deleted item is gone from the file too.
func TestStorePathDeleteRemovesTheRow(t *testing.T) {
	ctx := context.Background()
	var calls int
	path, endpoint := filledStorePath(t, &calls)

	s := newStore(t, memory.WithEmbeddings(endpoint, "fake", 16), memory.WithStorePath(path))
	require.NoError(t, s.Delete(ctx, "item-0"))
	require.NoError(t, s.Close())

	again := newStore(t, memory.WithStorePath(path))
	t.Cleanup(func() { _ = again.Close() })
	_, err := again.Get(ctx, "item-0")
	assert.True(t, xray.IsNotFound(err))
	sum, err := again.Summary(ctx)
	require.NoError(t, err)
	assert.Equal(t, len(storePathWrites())-1, sum.Total)
}

func TestStorePathAndFileAreExclusive(t *testing.T) {
	dir := t.TempDir()
	_, err := memory.New(context.Background(),
		memory.WithFile(filepath.Join(dir, "m.json")), memory.WithStorePath(filepath.Join(dir, "m.db")))
	assert.Error(t, err)
}

// downServer is an embedding endpoint that refuses every request.
func downServer(t *testing.T, calls *int) string {
	t.Helper()
	ts := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		*calls++
		http.Error(w, "model not loaded", http.StatusServiceUnavailable)
	}))
	t.Cleanup(ts.Close)
	return ts.URL
}

// A restore whose embedder fails does not fail New: the items stay for keyword
// search, and RestoreFailures names them. A later start with the embedder back
// embeds them and reports nothing.
func TestStorePathEmbedFailureReported(t *testing.T) {
	ctx := context.Background()
	writes := storePathWrites()

	// A file whose rows have no vector: written by a store without an embedder.
	path := filepath.Join(t.TempDir(), "memory.db")
	plain := newStore(t, memory.WithStorePath(path))
	for _, w := range writes {
		_, err := plain.Upsert(ctx, w)
		require.NoError(t, err)
	}
	ids, err := plain.RestoreFailures()
	assert.Empty(t, ids)
	assert.NoError(t, err)
	require.NoError(t, plain.Close())

	var downCalls int
	down, err := memory.New(ctx, memory.WithEmbeddings(downServer(t, &downCalls), "fake", 16), memory.WithStorePath(path))
	require.NoError(t, err, "a failed embed must not fail New")
	assert.Positive(t, downCalls, "the restore asked the model")
	ids, err = down.RestoreFailures()
	assert.Len(t, ids, len(writes), "every item was restored without a vector")
	assert.ElementsMatch(t, []string{"item-0", "item-1", "item-2", "item-3", "item-4"}, ids)
	assert.ErrorContains(t, err, "503")
	got, gerr := down.Get(ctx, "item-1")
	require.NoError(t, gerr, "the item is kept")
	assert.Equal(t, writes[1].Content, got.Content)
	assert.Contains(t, searchIDs(t, down, "outage"), "item-1", "keyword search still finds the item")
	require.NoError(t, down.Close())

	var calls int
	up := newStore(t, memory.WithEmbeddings(embeddingServer(t, &calls), "fake", 16), memory.WithStorePath(path))
	t.Cleanup(func() { _ = up.Close() })
	assert.GreaterOrEqual(t, calls, len(writes), "the next start embedded the items")
	ids, err = up.RestoreFailures()
	assert.Empty(t, ids)
	assert.NoError(t, err)
}

// rowWrites counts the writes to the cells table of the store file at path,
// as triggers record them: the rows a save inserted, updated and deleted.
type rowWrites struct{ db *sql.DB }

func watchRowWrites(t *testing.T, path string) *rowWrites {
	t.Helper()
	db, err := sql.Open("sqlite", "file:"+path+"?_pragma=busy_timeout(5000)")
	require.NoError(t, err)
	t.Cleanup(func() { _ = db.Close() })
	_, err = db.Exec(`
		CREATE TABLE row_writes (op TEXT NOT NULL, name TEXT NOT NULL);
		CREATE TRIGGER cells_ins AFTER INSERT ON cells BEGIN INSERT INTO row_writes VALUES ('insert', NEW.name); END;
		CREATE TRIGGER cells_upd AFTER UPDATE ON cells BEGIN INSERT INTO row_writes VALUES ('update', NEW.name); END;
		CREATE TRIGGER cells_del AFTER DELETE ON cells BEGIN INSERT INTO row_writes VALUES ('delete', OLD.name); END;`)
	require.NoError(t, err)
	return &rowWrites{db: db}
}

// take returns the writes recorded since the last take, as "op name", and
// forgets them.
func (w *rowWrites) take(t *testing.T) []string {
	t.Helper()
	rows, err := w.db.Query(`SELECT op, name FROM row_writes ORDER BY rowid`)
	require.NoError(t, err)
	var out []string
	for rows.Next() {
		var op, name string
		require.NoError(t, rows.Scan(&op, &name))
		out = append(out, op+" "+name)
	}
	require.NoError(t, rows.Err())
	require.NoError(t, rows.Close())
	_, err = w.db.Exec(`DELETE FROM row_writes`)
	require.NoError(t, err)
	return out
}

// A save writes only what changed: an edit of one item rewrites one row, a
// delete removes one row, and a start or a close with nothing changed writes
// none. A restart then has every item, and embeds nothing.
func TestStorePathDeltaWrite(t *testing.T) {
	ctx := context.Background()
	var calls int
	path, endpoint := filledStorePath(t, &calls)
	writes := watchRowWrites(t, path)

	s := newStore(t, memory.WithEmbeddings(endpoint, "fake", 16), memory.WithStorePath(path))
	assert.Empty(t, writes.take(t), "a start with every vector current")

	edit := storePathWrites()[2]
	edit.Content = "production deploys stop on thursday evening"
	_, err := s.Upsert(ctx, edit)
	require.NoError(t, err)
	edited := writes.take(t)
	require.Len(t, edited, 1, "an edit of one item: %v", edited)
	assert.Contains(t, edited[0], "update ")

	require.NoError(t, s.Delete(ctx, "item-0"))
	deleted := writes.take(t)
	require.Len(t, deleted, 1, "a delete of one item: %v", deleted)
	assert.Contains(t, deleted[0], "delete ")

	require.NoError(t, s.Close())
	assert.Empty(t, writes.take(t), "a close with nothing changed")

	calls = 0
	again := newStore(t, memory.WithEmbeddings(endpoint, "fake", 16), memory.WithStorePath(path))
	t.Cleanup(func() { _ = again.Close() })
	assert.Equal(t, 0, calls, "the restart embedded an item")
	sum, err := again.Summary(ctx)
	require.NoError(t, err)
	assert.Equal(t, len(storePathWrites())-1, sum.Total)
	got, err := again.Get(ctx, edit.ID)
	require.NoError(t, err)
	assert.Equal(t, edit.Content, got.Content)
	for _, w := range storePathWrites()[1:] {
		_, err := again.Get(ctx, w.ID)
		assert.NoError(t, err, w.ID)
	}
}

// UpsertWith sets a deadline and links on write: an item past its deadline
// leaves search, a link shows on the item, an unknown relation refuses the
// write, and deadline and links survive a restart on the store file.
func TestStore_UpsertWithDeadlineAndLinks(t *testing.T) {
	ctx := context.Background()
	path := filepath.Join(t.TempDir(), "memory.db")
	s := newStore(t, memory.WithStorePath(path))
	pattern := func(id, content string) xray.Write {
		return xray.Write{ID: id, Kind: xray.KindOperationalPattern, Scope: xray.ScopePublic, Title: id, Content: content}
	}
	past := time.Now().Add(-time.Hour)
	future := time.Now().Add(240 * time.Hour).Truncate(time.Second)

	_, err := s.UpsertWith(ctx, pattern("gone", "deploy freeze on friday afternoon"), memory.StaleAfter(past))
	require.NoError(t, err)
	link := xray.Link{ToID: "gone", Relation: "caused_by", Weight: 1}
	_, err = s.UpsertWith(ctx, pattern("kept", "deploy freeze lifted on friday morning"), memory.StaleAfter(future), memory.LinkTo(link))
	require.NoError(t, err)
	_, err = s.UpsertWith(ctx, pattern("bad", "deploy freeze"), memory.LinkTo(xray.Link{ToID: "kept", Relation: "because"}))
	require.Error(t, err, "a relation outside the closed set refuses the write")
	_, err = s.Get(ctx, "bad")
	require.True(t, xray.IsNotFound(err), "a refused write leaves no item: %v", err)

	assertDeadlineAndLink := func(t *testing.T, s *memory.Store) {
		t.Helper()
		assert.Equal(t, []string{"kept"}, searchIDs(t, s, "deploy freeze friday"), "the item past its deadline is not found")
		kept, err := s.Get(ctx, "kept")
		require.NoError(t, err)
		require.NotNil(t, kept.StaleAfter)
		assert.True(t, kept.StaleAfter.Equal(future), "deadline %v, want %v", kept.StaleAfter, future)
		require.Len(t, kept.Links, 1)
		assert.Equal(t, "gone", kept.Links[0].ToID)
		assert.Equal(t, "caused_by", kept.Links[0].Relation)
	}
	assertDeadlineAndLink(t, s)
	require.NoError(t, s.Close())

	assertDeadlineAndLink(t, newStore(t, memory.WithStorePath(path)))
}

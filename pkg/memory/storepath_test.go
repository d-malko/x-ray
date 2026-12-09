package memory_test

import (
	"context"
	"fmt"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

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

package memory_test

import (
	"context"
	"os"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/triageagent-dev/x-ray/v2/pkg/memory"
	"github.com/triageagent-dev/x-ray/v2/pkg/xray"
)

var graphQueries = []string{"incident", "retries", "friday deploys", "cache snapshot", "slice check"}

// vectorAnswers is what the search graphs alone answer to graphQueries: every
// item, ranked, so a tie at the cut cannot tell two right graphs apart.
func vectorAnswers(t *testing.T, s *memory.Store) map[string][]string {
	t.Helper()
	out := map[string][]string{}
	for _, q := range graphQueries {
		ids, err := memory.VectorSearchIDs(s, q, 10)
		require.NoError(t, err)
		require.NotEmpty(t, ids, q)
		out[q] = ids
	}
	return out
}

func openStorePath(t *testing.T, endpoint, path string) *memory.Store {
	t.Helper()
	return newStore(t, memory.WithEmbeddings(endpoint, "fake", 16), memory.WithStorePath(path))
}

// A start that finds no graph file builds the graphs and writes the file; the
// next start reads it, inserts no vector, and the graphs answer as before.
func TestStorePathGraphReadOnSecondOpen(t *testing.T) {
	var calls int
	path, endpoint := filledStorePath(t, &calls)
	require.NoError(t, os.Remove(memory.GraphFile(path)))

	first := openStorePath(t, endpoint, path)
	assert.Equal(t, len(storePathWrites()), memory.GraphInserts(first), "the first open built every vector into the graph")
	assert.FileExists(t, memory.GraphFile(path), "the open that built the graphs wrote them")
	want := vectorAnswers(t, first)
	require.NoError(t, first.Close())

	second := openStorePath(t, endpoint, path)
	t.Cleanup(func() { _ = second.Close() })
	assert.Equal(t, 0, memory.GraphInserts(second), "the second open built the graph instead of reading it")
	assert.Equal(t, want, vectorAnswers(t, second))
}

// An item written after the graphs were read is in the file Close writes, and
// the next start finds it by vector.
func TestStorePathGraphKeepsNewItem(t *testing.T) {
	ctx := context.Background()
	var calls int
	path, endpoint := filledStorePath(t, &calls)

	s := openStorePath(t, endpoint, path)
	require.Equal(t, 0, memory.GraphInserts(s))
	res, err := s.Upsert(ctx, xray.Write{Kind: xray.KindOperationalPattern, Scope: xray.ScopePublic,
		Title: "Kafka lag", Content: "consumer lag alerts fire when partitions rebalance"})
	require.NoError(t, err)
	require.NoError(t, s.Close())

	again := openStorePath(t, endpoint, path)
	t.Cleanup(func() { _ = again.Close() })
	assert.Equal(t, 0, memory.GraphInserts(again), "Close did not write the changed graph")
	ids, err := memory.VectorSearchIDs(again, "consumer lag partitions rebalance", 1)
	require.NoError(t, err)
	assert.Equal(t, []string{res.ID}, ids)
}

// A damaged graph file, or one written for another set of items, is not used:
// the graphs are built and answer as a store that never had a file.
func TestStorePathGraphFileNotTrusted(t *testing.T) {
	ctx := context.Background()
	newItem := xray.Write{Kind: xray.KindOperationalPattern, Scope: xray.ScopePublic,
		Title: "Kafka lag", Content: "consumer lag alerts fire when partitions rebalance"}

	for name, spoil := range map[string]func(t *testing.T, path, endpoint string){
		"damaged": func(t *testing.T, path, _ string) {
			raw, err := os.ReadFile(memory.GraphFile(path))
			require.NoError(t, err)
			raw[len(raw)/2] ^= 0xff
			require.NoError(t, os.WriteFile(memory.GraphFile(path), raw, 0o600))
		},
		// The file of the same store before an item was written: the store a
		// process changed and did not close.
		"stale": func(t *testing.T, path, endpoint string) {
			old, err := os.ReadFile(memory.GraphFile(path))
			require.NoError(t, err)
			s := openStorePath(t, endpoint, path)
			_, err = s.Upsert(ctx, newItem)
			require.NoError(t, err)
			require.NoError(t, s.Close())
			require.NoError(t, os.WriteFile(memory.GraphFile(path), old, 0o600))
		},
		"foreign": func(t *testing.T, path, endpoint string) {
			other := path + ".other"
			s := openStorePath(t, endpoint, other)
			_, err := s.Upsert(ctx, newItem)
			require.NoError(t, err)
			require.NoError(t, s.Close())
			raw, err := os.ReadFile(memory.GraphFile(other))
			require.NoError(t, err)
			require.NoError(t, os.WriteFile(memory.GraphFile(path), raw, 0o600))
		},
	} {
		t.Run(name, func(t *testing.T) {
			var calls int
			path, endpoint := filledStorePath(t, &calls)
			spoil(t, path, endpoint)

			// The answers of the same cells with no graph file at all.
			raw, err := os.ReadFile(memory.GraphFile(path))
			require.NoError(t, err)
			require.NoError(t, os.Remove(memory.GraphFile(path)))
			ref := openStorePath(t, endpoint, path)
			want := vectorAnswers(t, ref)
			wantLag, err := memory.VectorSearchIDs(ref, "consumer lag partitions rebalance", 1)
			require.NoError(t, err)
			require.NoError(t, ref.Close())
			require.NoError(t, os.WriteFile(memory.GraphFile(path), raw, 0o600))

			s := openStorePath(t, endpoint, path)
			t.Cleanup(func() { _ = s.Close() })
			assert.Positive(t, memory.GraphInserts(s), "the spoiled graph file was used")
			assert.Equal(t, want, vectorAnswers(t, s))
			gotLag, err := memory.VectorSearchIDs(s, "consumer lag partitions rebalance", 1)
			require.NoError(t, err)
			assert.Equal(t, wantLag, gotLag)
		})
	}
}

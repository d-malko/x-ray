package xray

import (
	"context"
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	mcell "github.com/triageagent-dev/x-ray/v2/api/v1"
	"github.com/triageagent-dev/x-ray/v2/pkg/memstore/index"
)

// ── export as cells, restore with no embedder call ──────────────────────────
//
// A program that persists the store itself writes ExportCells and reads it back
// with RestoreCell. A cell whose vector and fingerprint match its text is seeded
// from the vector it carries; only a cell whose text changed is embedded again.

// cloneCells deep-copies cells, so a restore that sets a vector on one cell does
// not touch the exported set another restore reads.
func cloneCells(cells []mcell.MemoryCell) []mcell.MemoryCell {
	out := make([]mcell.MemoryCell, len(cells))
	for i := range cells {
		cells[i].DeepCopyInto(&out[i])
	}
	return out
}

func TestRestoreCellNoEmbed(t *testing.T) {
	ctx := context.Background()
	src, _ := newSemanticStore(t)
	src.SetWriteDedup(false)

	const n = 5
	var public []string
	for i := 0; i < n; i++ {
		res, errMsg := src.Upsert(ctx, "", "note", "public", fmt.Sprintf("title %d", i),
			fmt.Sprintf("distinct content number %d about subject %d", i, i), "author", "", "", nil, nil)
		require.Empty(t, errMsg)
		public = append(public, res.ID)
	}
	priv, errMsg := src.Upsert(ctx, "", "note", "private", "secret", "private content", "alice", "", "", nil, nil)
	require.Empty(t, errMsg)

	cells := src.ExportCells()
	require.Len(t, cells, n+1)
	byID := map[string]mcell.MemoryCell{}
	for _, c := range cells {
		byID[c.Spec.ID] = c
	}
	for _, id := range public {
		c := byID[id]
		assert.NotEmpty(t, c.Spec.Embedding, "a public cell carries its vector")
		assert.NotEmpty(t, c.Annotations[index.FingerprintAnnotation], "and the fingerprint of its text")
		assert.Equal(t, "author", c.Spec.Subject, "a public cell keeps its subject")
	}
	pc := byID[priv.ID]
	assert.Empty(t, pc.Spec.Embedding, "a private cell is never in the vector index, so carries no vector")
	assert.Empty(t, pc.Spec.Subject, "with no instance, a private cell's subject is the empty instance")
	assert.Contains(t, pc.Spec.Tags, "user:alice", "and its owner is a user: tag")

	t.Run("unchanged cells are seeded from their vector", func(t *testing.T) {
		dst, calls := newSemanticStore(t)
		for _, c := range cloneCells(cells) {
			changed, err := dst.RestoreCell(ctx, &c)
			require.NoError(t, err)
			assert.False(t, changed, "cell %s", c.Spec.ID)
		}
		assert.Zero(t, calls.Load(), "restore calls the model for no cell")
		assert.EqualValues(t, n, dst.cells.CollectionSize(), "every public cell is in the vector index")

		for i, id := range public {
			assert.Equal(t, src.cells.Embedding(id), dst.cells.Embedding(id), "the vector is the exported one")
			hits := dst.Search(ctx, fmt.Sprintf("distinct content number %d about subject %d", i, i), "", "", 3)
			require.NotEmpty(t, hits)
			assert.Equal(t, id, hits[0].ID)
			got := dst.Get(id)
			require.NotNil(t, got)
			assert.Equal(t, "author", got.Subject, "the subject survives the round trip")
		}

		assert.Nil(t, dst.cells.Embedding(priv.ID), "a private cell is not seeded")
		got, ok := dst.eng.Get(priv.ID)
		require.True(t, ok, "but the private item is held")
		assert.Equal(t, "alice", viewOf(got).Subject, "and reads as owned by alice")
	})

	t.Run("a changed text is embedded once", func(t *testing.T) {
		dst, calls := newSemanticStore(t)
		edited := cloneCells(cells)
		changedID := ""
		for i := range edited {
			if edited[i].Spec.ID == public[2] {
				edited[i].Spec.Content = "rewritten content"
				changedID = public[2]
			}
		}
		require.NotEmpty(t, changedID)
		var rewritten []string
		for i := range edited {
			changed, err := dst.RestoreCell(ctx, &edited[i])
			require.NoError(t, err)
			if changed {
				rewritten = append(rewritten, edited[i].Spec.ID)
				assert.Equal(t, dst.cells.EmbeddingFingerprint(entryOfCell(&edited[i]), edited[i].Spec.Embedding),
					edited[i].Annotations[index.FingerprintAnnotation], "the new vector carries its fingerprint")
			}
		}
		assert.EqualValues(t, 1, calls.Load(), "only the changed cell calls the model")
		assert.Equal(t, []string{changedID}, rewritten)
		assert.NotEqual(t, src.cells.Embedding(changedID), dst.cells.Embedding(changedID), "the changed cell has a new vector")
	})
}

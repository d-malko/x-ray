package xray

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"

	mcell "github.com/triageagent-dev/x-ray/v2/api/v1"
	"github.com/triageagent-dev/x-ray/v2/pkg/memstore/index"
)

// ── SQLiteCells: the cell file of ADR-071 phase 2 ───────────────────────────

// exportedCells writes n public notes into a semantic store and returns its
// ExportCells, every cell with its vector and fingerprint.
func exportedCells(t *testing.T, n int) []mcell.MemoryCell {
	t.Helper()
	src, _ := newSemanticStore(t)
	src.SetWriteDedup(false)
	for i := 0; i < n; i++ {
		_, errMsg := src.Upsert(context.Background(), "", "note", "public", fmt.Sprintf("title %d", i),
			fmt.Sprintf("distinct content number %d about subject %d", i, i), "author", "", "", nil, nil)
		require.Empty(t, errMsg)
	}
	cells := src.ExportCells()
	require.Len(t, cells, n)
	for _, c := range cells {
		require.NotEmpty(t, c.Spec.Embedding)
		require.NotEmpty(t, c.Annotations[index.FingerprintAnnotation])
	}
	return cells
}

func manifestsByName(t *testing.T, cells []mcell.MemoryCell) map[string]string {
	t.Helper()
	out := map[string]string{}
	for i := range cells {
		b, err := json.Marshal(&cells[i])
		require.NoError(t, err)
		out[cells[i].Name] = string(b)
	}
	return out
}

func loadCells(t *testing.T, s *SQLiteCells) []mcell.MemoryCell {
	t.Helper()
	cells, err := s.Load(context.Background())
	require.NoError(t, err)
	return cells
}

func TestSQLiteCellsContract(t *testing.T) {
	ctx := context.Background()
	cells := exportedCells(t, 3)
	stale := metav1.NewTime(time.Unix(1_900_000_000, 0))
	cells[0].Spec.StaleAfter = &stale
	cells[0].Spec.Tags = append(cells[0].Spec.Tags, "tenant/alpha")

	path := filepath.Join(t.TempDir(), "xray", "cells.db")
	s, err := OpenSQLiteCells(path)
	require.NoError(t, err)
	t.Cleanup(func() { s.Close() })

	require.NoError(t, s.Apply(ctx, cells, nil))

	t.Run("load returns the manifests byte for byte, vector and fingerprint included", func(t *testing.T) {
		got := loadCells(t, s)
		assert.Equal(t, manifestsByName(t, cells), manifestsByName(t, got))
		byName := map[string]mcell.MemoryCell{}
		for _, c := range got {
			byName[c.Name] = c
		}
		for _, c := range cells {
			assert.Equal(t, c.Spec.Embedding, byName[c.Name].Spec.Embedding)
			assert.Equal(t, c.Annotations[index.FingerprintAnnotation], byName[c.Name].Annotations[index.FingerprintAnnotation])
		}
	})

	t.Run("the columns are derived from the manifest", func(t *testing.T) {
		var kind, tenant string
		var staleAfter, updatedAt int64
		require.NoError(t, s.db.QueryRowContext(ctx,
			`SELECT kind, tenant, stale_after, updated_at FROM cells WHERE name = ?`, cells[0].Name).
			Scan(&kind, &tenant, &staleAfter, &updatedAt))
		assert.Equal(t, "note", kind)
		assert.Equal(t, "alpha", tenant)
		assert.Equal(t, stale.Unix(), staleAfter)
		assert.Equal(t, cells[0].Spec.UpdatedAt.Unix(), updatedAt)
	})

	t.Run("delete removes the row", func(t *testing.T) {
		require.NoError(t, s.Apply(ctx, nil, []string{cells[2].Name}))
		assert.Equal(t, manifestsByName(t, cells[:2]), manifestsByName(t, loadCells(t, s)))
	})

	t.Run("a batch that fails midway leaves nothing behind", func(t *testing.T) {
		before := manifestsByName(t, loadCells(t, s))
		edited := cells[0].DeepCopy()
		edited.Spec.Content = "rewritten by a batch that fails"
		nameless := cells[2].DeepCopy()
		nameless.Name = ""
		err := s.Apply(ctx, []mcell.MemoryCell{*edited, cells[2], *nameless}, []string{cells[1].Name})
		require.Error(t, err)
		assert.Equal(t, before, manifestsByName(t, loadCells(t, s)))
	})

	t.Run("the file is private to the user", func(t *testing.T) {
		for _, p := range []string{path, path + "-wal"} {
			fi, err := os.Stat(p)
			require.NoError(t, err)
			assert.Equal(t, os.FileMode(0o600), fi.Mode().Perm(), p)
		}
		fi, err := os.Stat(filepath.Dir(path))
		require.NoError(t, err)
		assert.Equal(t, os.FileMode(0o700), fi.Mode().Perm())
	})

	t.Run("a reopened file sees what was written", func(t *testing.T) {
		want := manifestsByName(t, loadCells(t, s))
		require.NoError(t, s.Close())
		again, err := OpenSQLiteCells(path)
		require.NoError(t, err)
		t.Cleanup(func() { again.Close() })
		assert.Equal(t, want, manifestsByName(t, loadCells(t, again)))
	})

	t.Run("export, apply, and a new process restores with no model call", func(t *testing.T) {
		file := filepath.Join(t.TempDir(), "restore.db")
		w, err := OpenSQLiteCells(file)
		require.NoError(t, err)
		require.NoError(t, w.Apply(ctx, exportedCells(t, 5), nil))
		require.NoError(t, w.Close())

		cmd := exec.Command(os.Args[0], "-test.run=^TestSQLiteCellsRestoreChild$", "-test.count=1", "-test.v")
		cmd.Env = append(os.Environ(), "XRAY_CELLS_CHILD_DB="+file)
		out, err := cmd.CombinedOutput()
		require.NoError(t, err, "%s", out)
		assert.Contains(t, string(out), "--- PASS: TestSQLiteCellsRestoreChild")
	})
}

// TestSQLiteCellsRestoreChild is the new process of the contract above: it
// opens the file the parent wrote, restores every cell into a fresh store and
// counts the model calls. It runs only when the parent names the file.
func TestSQLiteCellsRestoreChild(t *testing.T) {
	file := os.Getenv("XRAY_CELLS_CHILD_DB")
	if file == "" {
		t.Skip("run by TestSQLiteCellsContract")
	}
	ctx := context.Background()
	s, err := OpenSQLiteCells(file)
	require.NoError(t, err)
	defer s.Close()
	cells := loadCells(t, s)
	require.Len(t, cells, 5)

	dst, calls := newSemanticStore(t)
	for i := range cells {
		changed, err := dst.RestoreCell(ctx, &cells[i])
		require.NoError(t, err)
		assert.False(t, changed, "cell %s", cells[i].Name)
	}
	assert.Zero(t, calls.Load(), "restore from the file calls the model for no cell")
	assert.EqualValues(t, 5, dst.cells.CollectionSize())
	for _, c := range cells {
		assert.Equal(t, c.Spec.Embedding, index.EncodeEmbedding(dst.cells.Embedding(c.Spec.ID)), "the vector is the stored one")
	}
}

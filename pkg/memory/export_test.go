package memory

import (
	"context"
	"sort"
)

// GraphInserts counts the vectors the store inserted into its search graphs
// (index.CellStore.GraphInserts): zero for a store that read them from a file.
func GraphInserts(s *Store) int {
	if c := s.m.CellIndex(); c != nil {
		return c.GraphInserts()
	}
	return 0
}

// VectorSearchIDs asks the search graphs alone, no keyword channel, for the
// ids nearest to query, best first; equal scores in id order, so two graphs
// that rank a tie differently answer the same.
func VectorSearchIDs(s *Store, query string, k int) ([]string, error) {
	hits, err := s.m.CellIndex().Search(context.Background(), query, k, "")
	if err != nil {
		return nil, err
	}
	sort.SliceStable(hits, func(i, j int) bool {
		if hits[i].Score != hits[j].Score {
			return hits[i].Score > hits[j].Score
		}
		return hits[i].Document.ID < hits[j].Document.ID
	})
	ids := make([]string, 0, len(hits))
	for _, h := range hits {
		ids = append(ids, h.Document.ID)
	}
	return ids, nil
}

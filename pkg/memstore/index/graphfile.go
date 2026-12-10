package index

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/gob"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
)

// The graph file keeps each subject's HNSW graph next to the store, so a start
// whose vectors have not changed reads the graphs instead of inserting every
// vector again (an insert is the cost of a start: ~30s at 5750 cells of 1024
// dimensions). Each graph carries the fingerprint of the cells it was built
// from (id and vector, in id order); a graph whose fingerprint differs from the
// cells the store restored is not used, and that subject is built as before.
//
// Layout: graphFileMagic, the SHA-256 of the payload, the payload (gob of
// graphFile). A file whose payload does not match its digest is not read.

var graphFileMagic = []byte("xray-memory-hnsw/1\n")

type graphFile struct {
	Subjects []graphFileSubject
}

type graphFileSubject struct {
	Name        string
	Fingerprint [sha256.Size]byte
	// Nodes is the graph as hnsw.Write puts it: key/value pairs.
	Nodes map[string][]byte
}

// SavedGraphs is a graph file as ReadGraphs read it.
type SavedGraphs struct {
	subjects map[string]graphFileSubject
	combined [sha256.Size]byte
}

// graphKV is the key/value store hnsw.Write and hnsw.Read talk to.
type graphKV map[string][]byte

func (kv graphKV) Put(k, v []byte) error {
	kv[string(k)] = append([]byte(nil), v...)
	return nil
}

func (kv graphKV) Get(k []byte) ([]byte, error) {
	v, ok := kv[string(k)]
	if !ok {
		return nil, fmt.Errorf("graph node %q missing", k)
	}
	return v, nil
}

// fingerprintEntries hashes the entries that have a vector, in id order: id and
// vector bits. n is how many there are. The caller holds the index's lock.
func fingerprintEntries(entries map[string]cellEntry) (fp [sha256.Size]byte, n int) {
	ids := make([]string, 0, len(entries))
	for id, e := range entries {
		if len(e.Embedding) > 0 {
			ids = append(ids, id)
		}
	}
	sort.Strings(ids)
	h := sha256.New()
	var buf [8]byte
	for _, id := range ids {
		vec := entries[id].Embedding
		binary.LittleEndian.PutUint64(buf[:], uint64(len(id)))
		h.Write(buf[:])
		h.Write([]byte(id))
		binary.LittleEndian.PutUint64(buf[:], uint64(len(vec)))
		h.Write(buf[:])
		for _, x := range vec {
			binary.LittleEndian.PutUint32(buf[:4], math.Float32bits(x))
			h.Write(buf[:4])
		}
	}
	copy(fp[:], h.Sum(nil))
	return fp, len(ids)
}

// combinedFingerprint hashes the subjects' fingerprints in name order.
func combinedFingerprint(fps map[string][sha256.Size]byte) [sha256.Size]byte {
	names := make([]string, 0, len(fps))
	for name := range fps {
		names = append(names, name)
	}
	sort.Strings(names)
	h := sha256.New()
	for _, name := range names {
		fp := fps[name]
		fmt.Fprintf(h, "%d:%s", len(name), name)
		h.Write(fp[:])
	}
	var out [sha256.Size]byte
	copy(out[:], h.Sum(nil))
	return out
}

func (s *CellStore) namedSubjects() map[string]*subjectIndex {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make(map[string]*subjectIndex, len(s.subjects))
	for name, idx := range s.subjects {
		out[name] = idx
	}
	return out
}

// DeferGraphs makes every later insert fill the cell entries without touching
// the graphs, until FinishGraphs. A store restoring its cells calls it first,
// so the graphs are read from a file or built once, not grown cell by cell.
func (s *CellStore) DeferGraphs() {
	s.mu.Lock()
	s.deferGraphs = true
	s.mu.Unlock()
}

// FinishGraphs ends DeferGraphs. Each subject whose cells match a graph in
// saved (same fingerprint, same nodes) takes that graph; every other subject
// is built from its cells. saved may be nil. read and built count the subjects
// with vectors taken each way.
func (s *CellStore) FinishGraphs(saved *SavedGraphs) (read, built int) {
	s.mu.Lock()
	s.deferGraphs = false
	if saved != nil {
		s.graphsWritten = saved.combined
	}
	s.mu.Unlock()
	for name, idx := range s.namedSubjects() {
		idx.mu.Lock()
		fp, n := fingerprintEntries(idx.entries)
		if g, ok := saved.subject(name); ok && n > 0 && g.Fingerprint == fp {
			if graph, err := readGraph(g.Nodes, idx.entries); err == nil {
				idx.index = graph
				idx.dirty = false
				idx.mu.Unlock()
				read++
				continue
			}
		}
		idx.mu.Unlock()
		idx.freshen()
		if n > 0 {
			built++
		}
	}
	return read, built
}

func (g *SavedGraphs) subject(name string) (graphFileSubject, bool) {
	if g == nil {
		return graphFileSubject{}, false
	}
	sub, ok := g.subjects[name]
	return sub, ok
}

// readGraph decodes a graph and checks that every node is a cell of entries
// with its current vector. A decode that panics on a damaged node is an error.
func readGraph(nodes map[string][]byte, entries map[string]cellEntry) (graph *hnswGraph, err error) {
	defer func() {
		if r := recover(); r != nil {
			err = fmt.Errorf("decode graph: %v", r)
		}
	}()
	graph = newGraph()
	if err := graph.Read(graphKV(nodes)); err != nil {
		return nil, err
	}
	// Not one node per entry: the graph folds an equal vector into the node it
	// finds, so two cells with one vector share a node, here as in a build.
	for _, node := range graph.Nodes().Heap {
		e, ok := entries[node.Vector.Key]
		if !ok || !sameVector(e.Embedding, node.Vector.Vec) {
			return nil, fmt.Errorf("graph node %q is not a current cell", node.Vector.Key)
		}
	}
	return graph, nil
}

// ReadGraphs reads a graph file WriteGraphs wrote. A missing, damaged or
// foreign file is an error; the caller builds the graphs instead.
func ReadGraphs(path string) (*SavedGraphs, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if !bytes.HasPrefix(raw, graphFileMagic) || len(raw) < len(graphFileMagic)+sha256.Size {
		return nil, errors.New("not a memory graph file")
	}
	raw = raw[len(graphFileMagic):]
	sum, payload := raw[:sha256.Size], raw[sha256.Size:]
	if got := sha256.Sum256(payload); !bytes.Equal(got[:], sum) {
		return nil, errors.New("memory graph file is damaged")
	}
	var f graphFile
	if err := gob.NewDecoder(bytes.NewReader(payload)).Decode(&f); err != nil {
		return nil, fmt.Errorf("decode memory graph file: %w", err)
	}
	out := &SavedGraphs{subjects: make(map[string]graphFileSubject, len(f.Subjects))}
	fps := make(map[string][sha256.Size]byte, len(f.Subjects))
	for _, sub := range f.Subjects {
		out.subjects[sub.Name] = sub
		fps[sub.Name] = sub.Fingerprint
	}
	out.combined = combinedFingerprint(fps)
	return out, nil
}

// WriteGraphs writes every subject's graph with its fingerprint to path,
// atomically (a temporary file renamed over it), unless the file already holds
// these graphs: the last one read or written has the same fingerprints.
// written reports whether it wrote. A subject whose graph is stale is built
// first; one changed while it is written is left out, so the next start
// builds it.
func (s *CellStore) WriteGraphs(path string) (written bool, err error) {
	subjects := s.namedSubjects()
	fps := make(map[string][sha256.Size]byte, len(subjects))
	for name, idx := range subjects {
		idx.freshen()
		idx.mu.RLock()
		if fp, n := fingerprintEntries(idx.entries); n > 0 && !idx.dirty {
			fps[name] = fp
		}
		idx.mu.RUnlock()
	}
	s.mu.RLock()
	same := combinedFingerprint(fps) == s.graphsWritten
	s.mu.RUnlock()
	if same {
		return false, nil
	}

	var f graphFile
	for name, idx := range subjects {
		want, ok := fps[name]
		if !ok {
			continue
		}
		idx.mu.RLock()
		fp, _ := fingerprintEntries(idx.entries)
		if fp != want || idx.dirty {
			idx.mu.RUnlock()
			delete(fps, name)
			continue
		}
		kv := graphKV{}
		err := idx.index.Write(kv)
		idx.mu.RUnlock()
		if err != nil {
			return false, fmt.Errorf("encode graph of %q: %w", name, err)
		}
		f.Subjects = append(f.Subjects, graphFileSubject{Name: name, Fingerprint: fp, Nodes: kv})
	}
	var payload bytes.Buffer
	if err := gob.NewEncoder(&payload).Encode(&f); err != nil {
		return false, fmt.Errorf("encode memory graph file: %w", err)
	}
	if err := writeFileAtomic(path, payload.Bytes()); err != nil {
		return false, err
	}
	s.mu.Lock()
	s.graphsWritten = combinedFingerprint(fps)
	s.mu.Unlock()
	return true, nil
}

func writeFileAtomic(path string, payload []byte) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), ".xray-memory-hnsw-*")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	sum := sha256.Sum256(payload)
	for _, b := range [][]byte{graphFileMagic, sum[:], payload} {
		if _, err := tmp.Write(b); err != nil {
			tmp.Close()
			return err
		}
	}
	if err := tmp.Chmod(0o600); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

// GraphInserts counts the vectors inserted into the graphs since the store was
// made, builds included: a store that read its graphs from a file inserts none.
func (s *CellStore) GraphInserts() int {
	total := 0
	for _, idx := range s.snapshotSubjects() {
		idx.mu.RLock()
		total += idx.inserts
		idx.mu.RUnlock()
	}
	return total
}

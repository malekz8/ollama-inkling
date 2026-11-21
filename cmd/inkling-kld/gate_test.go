package main

import "testing"

const sampleVMStat = `Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                               12345.
Pages active:                            200000.
Pages inactive:                          190000.
Pages speculative:                         5000.
Pages throttled:                              0.
Pages wired down:                        150000.
Pages purgeable:                           1000.
"Translation faults":                 123456789.
Pages copy-on-write:                    1234567.
Anonymous pages:                         250000.
Pages occupied by compressor:             50000.
`

func TestParseVMStat(t *testing.T) {
	used, err := parseVMStat(sampleVMStat)
	if err != nil {
		t.Fatal(err)
	}
	if want := int64(150000+250000+50000) * 16384; used != want {
		t.Fatalf("used %d, want %d", used, want)
	}
	if _, err := parseVMStat("Pages wired down: 1."); err == nil {
		t.Fatal("expected an error without a page size")
	}
}

func TestGate(t *testing.T) {
	g := gate{reclaimable: 8e9, fixed: 1.82e9, budget: 2.5e9, kv: 0.2e9, scratch: 0.8e9, margin: 2.5e9}
	if g.need() != 7.82e9 || !g.ok() {
		t.Fatalf("need %d ok %v", g.need(), g.ok())
	}
	g.reclaimable = 7e9
	if g.ok() {
		t.Fatal("gate should refuse")
	}
}

func TestCapTokens(t *testing.T) {
	docs := capTokens([][]int32{{1, 2, 3}, {4, 5, 6}, {7}}, 4)
	if len(docs) != 2 || len(docs[1]) != 1 {
		t.Fatalf("capTokens: %v", docs)
	}
}

package inkling2

import "testing"

func TestAutoBudget(t *testing.T) {
	if _, ok, _ := parseAutoBudget("2750"); ok {
		t.Fatal("a number is not auto")
	}
	a, ok, err := parseAutoBudget("auto")
	if !ok || err != nil || a.minB != 2000e6 || a.maxB != 5000e6 {
		t.Fatalf("auto: %+v %v %v", a, ok, err)
	}
	if _, _, err := parseAutoBudget("auto:3000-2000"); err == nil {
		t.Fatal("inverted range accepted")
	}
	a, _, _ = parseAutoBudget("auto:2000-4000")
	pool, cache := int64(128e6), int64(512<<20)
	if got := a.choose(5e9, nil, pool, cache); got != 2000e6 {
		t.Fatalf("little free memory: %d, want the floor", got)
	}
	if got := a.choose(7.4e9, nil, pool, cache); got <= 2000e6 || got >= 4000e6 {
		t.Fatalf("7.4 GB free: %d", got)
	}
	if got := a.choose(20e9, nil, pool, cache); got != 4000e6 {
		t.Fatalf("plenty free: %d, want the cap", got)
	}
	used, err := usedFromVMStat("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: 5.\nPages wired down: 10.\nAnonymous pages: 20.\nPages occupied by compressor: 2.\n")
	if err != nil || used != 32*16384 {
		t.Fatalf("vm_stat parse: %d %v", used, err)
	}
	if free, err := reclaimableMemory(); err == nil && free <= 0 {
		t.Fatalf("reclaimable %d", free)
	}
}

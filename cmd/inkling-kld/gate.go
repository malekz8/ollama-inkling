package main

import (
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"strconv"
	"time"
)

// gate is the RAM check before loading: the fixed weights, the expert
// budget, the KV caches, scratch and a margin must fit in the memory that
// can be reclaimed (total minus wired, anonymous and compressed pages).
type gate struct {
	reclaimable, fixed, budget, kv, scratch, margin int64
}

func (g gate) need() int64 { return g.fixed + g.budget + g.kv + g.scratch + g.margin }
func (g gate) ok() bool    { return g.reclaimable >= g.need() }

var (
	vmPageSize = regexp.MustCompile(`page size of (\d+) bytes`)
	vmLine     = regexp.MustCompile(`(?m)^(.+?):\s+(\d+)\.?$`)
)

// parseVMStat returns the bytes of wired, anonymous and compressor pages from
// vm_stat output.
func parseVMStat(out string) (used int64, err error) {
	m := vmPageSize.FindStringSubmatch(out)
	if m == nil {
		return 0, fmt.Errorf("vm_stat: no page size")
	}
	page, _ := strconv.ParseInt(m[1], 10, 64)
	pages := map[string]int64{}
	for _, l := range vmLine.FindAllStringSubmatch(out, -1) {
		n, _ := strconv.ParseInt(l[2], 10, 64)
		pages[l[1]] = n
	}
	for _, key := range []string{"Pages wired down", "Anonymous pages", "Pages occupied by compressor"} {
		n, ok := pages[key]
		if !ok {
			return 0, fmt.Errorf("vm_stat: no %q", key)
		}
		used += n * page
	}
	return used, nil
}

func reclaimableBytes() (int64, error) {
	total, err := totalMemory()
	if err != nil {
		return 0, err
	}
	out, err := exec.Command("vm_stat").Output()
	if err != nil {
		return 0, fmt.Errorf("vm_stat: %w", err)
	}
	used, err := parseVMStat(string(out))
	if err != nil {
		return 0, err
	}
	return total - used, nil
}

func pressureName(level uint32) string {
	switch {
	case level >= 4:
		return "critical"
	case level >= 2:
		return "warning"
	}
	return "normal"
}

// watchdog polls the memory pressure level and exits the process at
// critical (4): MLX state cannot be released safely from another goroutine,
// and exiting frees everything at once.
// criticalHold is how long critical memory pressure must last before the
// watchdog aborts.
const criticalHold = 5 * time.Second

func watchdog(every time.Duration) (stop func()) {
	done := make(chan struct{})
	go func() {
		ticker := time.NewTicker(every)
		defer ticker.Stop()
		last := uint32(1)
		// A short critical spike that settles is acceptable (user, 2026-11-21);
		// abort only when pressure stays critical for criticalHold.
		var criticalSince time.Time
		for {
			select {
			case <-done:
				return
			case <-ticker.C:
			}
			level, err := pressureLevel()
			if err != nil {
				continue
			}
			if level >= 4 {
				if criticalSince.IsZero() {
					criticalSince = time.Now()
				} else if time.Since(criticalSince) >= criticalHold {
					fmt.Fprintf(os.Stderr, "%s WATCHDOG: memory pressure critical for %s (level %d), aborting\n", time.Now().Format(time.TimeOnly), criticalHold, level)
					os.Exit(3)
				}
			} else {
				criticalSince = time.Time{}
			}
			if level != last {
				fmt.Fprintf(os.Stderr, "%s memory pressure %s (level %d)\n", time.Now().Format(time.TimeOnly), pressureName(level), level)
				last = level
			}
		}
	}()
	return func() { close(done) }
}
